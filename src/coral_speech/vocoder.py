"""Multiband convolutional vocoder: mel frames in, waveform out.

Shape of the problem. One mel frame covers a 10ms hop, so at 16kHz the vocoder
has to produce 160 samples for every frame it is given. Predicting four subband
signals at 4kHz instead of one signal at 16kHz cuts that to 40, and a fixed PQMF
synthesis filter recombines them. The filter is a transposed convolution with
constant taps, so it maps to the accelerator like everything else.

The generator is shaped as a SEANet decoder, the design SoundStream uses for its
decoder: each stage is a transposed convolution with kernel twice its stride,
followed by residual units of a dilated kernel-7 convolution and a pointwise
convolution at dilations 1, 3 and 9. It replaces an earlier hand-rolled stack of
paired kernel-3 convolutions with a better-validated design on the same
operations.

Every activation is ReLU. SEANet uses ELU and most published generators use
LeakyReLU, and the compiler maps neither (see results/op_support.md), so this is
trained rather than converted.

This module holds the shape of the model and the arithmetic that decides whether
it can run at all. The graph itself follows once the budget says it is worth
building.
"""

import dataclasses

import numpy as np
import tensorflow as tf

SAMPLE_RATE = 16000
HOP_SAMPLES = 160


@dataclasses.dataclass(frozen=True)
class VocoderConfig:
    """A generator as a prologue, a run of upsampling stages, and an epilogue.

    Channel width halves at every upsampling stage, which is what keeps the cost
    of the high-rate stages down: the widest tensors run at the lowest rate.
    """

    base_channels: int = 256
    upsample: tuple[int, ...] = (5, 4, 2)
    dilations: tuple[int, ...] = (1, 3, 9)
    kernel: int = 7
    edge_kernel: int = 7
    subbands: int = 4
    n_mels: int = 64
    pqmf_taps: int = 63
    # 0 means the tanh output is the subbands. Otherwise it is μ-law companded
    # subbands, expanded on the host; see companding.py.
    mu: int = 0

    def width(self, stage: int) -> int:
        """Channel width entering `stage`, counting the prologue as stage 0."""
        return self.base_channels >> stage

    def rate(self, stage: int) -> int:
        """Frames per mel frame at the input of `stage`."""
        rate = 1
        for factor in self.upsample[:stage]:
            rate *= factor
        return rate

    def total_upsample(self) -> int:
        rate = 1
        for factor in self.upsample:
            rate *= factor
        return rate

    def check(self) -> None:
        expected = HOP_SAMPLES // self.subbands
        assert self.total_upsample() == expected, (
            f"upsample {self.upsample} multiplies to {self.total_upsample()}, but "
            f"{self.subbands} subbands at a {HOP_SAMPLES}-sample hop need {expected}"
        )


def parameter_count(config: VocoderConfig) -> dict[str, int]:
    """Learned parameters. The PQMF filter is fixed, so it is not counted here."""
    counts = {"prologue": 0, "upsample": 0, "residual": 0, "epilogue": 0}
    base = config.base_channels

    counts["prologue"] = config.edge_kernel * config.n_mels * base + base
    for stage, factor in enumerate(config.upsample):
        wide, narrow = config.width(stage), config.width(stage + 1)
        counts["upsample"] += 2 * factor * narrow * wide + narrow
        for _ in config.dilations:
            counts["residual"] += (config.kernel * narrow * narrow + narrow) + (narrow * narrow + narrow)

    final = config.width(len(config.upsample))
    counts["epilogue"] = config.edge_kernel * final * config.subbands + config.subbands
    counts["total"] = sum(counts.values())
    return counts


def state_frames(config: VocoderConfig) -> list[tuple[int, int]]:
    """Left context every generator layer carries, as (frames, channels), in call order.

    The accelerator has no variable operations, so this crosses USB on every
    call in both directions exactly as the encoder's ring buffers do. The PQMF
    filterbank's own history is added in state_bytes, not here, because training
    runs the filterbank outside the generator.
    """
    shapes = [(config.edge_kernel - 1, config.n_mels)]
    for stage, factor in enumerate(config.upsample):
        wide, narrow = config.width(stage), config.width(stage + 1)
        # A transposed convolution with kernel 2s and stride s draws each output
        # from two input frames, so it needs one frame of input history.
        shapes.append((1, wide))
        for dilation in config.dilations:
            shapes.append(((config.kernel - 1) * dilation, narrow))

    final = config.width(len(config.upsample))
    shapes.append((config.edge_kernel - 1, final))
    return shapes


def history_frames(config: VocoderConfig) -> float:
    """Mel frames of history one output sample depends on: the receptive field.

    Each layer's left context is measured at its own rate, so it is divided by
    that rate to express it in mel frames.
    """
    total = config.edge_kernel - 1
    for stage in range(len(config.upsample)):
        total += 1 / config.rate(stage)
        dilated = sum((config.kernel - 1) * dilation for dilation in config.dilations)
        total += dilated / config.rate(stage + 1)
    return total + (config.edge_kernel - 1) / config.rate(len(config.upsample))


def state_bytes(config: VocoderConfig) -> int:
    # Frames that still write into the current output: ceil(taps / subbands),
    # less the current one.
    history = (config.pqmf_taps + config.subbands - 1) // config.subbands - 1
    filterbank = history * config.subbands
    return sum(frames * channels for frames, channels in state_frames(config)) + filterbank


def macs_per_sample(config: VocoderConfig) -> int:
    """Multiply-accumulates for one output audio sample, PQMF included.

    Weights fitting in SRAM says the model can be resident. This says whether it
    can keep up: at 16kHz the accelerator has 62.5 microseconds per sample.
    """
    base = config.base_channels
    total = config.edge_kernel * config.n_mels * base

    for stage, factor in enumerate(config.upsample):
        wide, narrow = config.width(stage), config.width(stage + 1)
        rate_in, rate_out = config.rate(stage), config.rate(stage + 1)
        total += rate_in * 2 * factor * narrow * wide
        for _ in config.dilations:
            total += rate_out * (config.kernel + 1) * narrow * narrow

    final = config.width(len(config.upsample))
    rate = config.rate(len(config.upsample))
    total += rate * config.edge_kernel * final * config.subbands
    total += rate * config.pqmf_taps * config.subbands
    return total // HOP_SAMPLES


def init_weights(config: VocoderConfig, seed: int = 0) -> dict:
    """Draws He-scaled float weights, holding exactly what parameter_count counts.

    The pointwise convolution closing each residual unit and the epilogue start
    at a tenth of the usual scale, so the untrained network is close to a chain
    of identities and 40x upsampling does not amplify noise at initialisation.
    """
    rng = np.random.default_rng(seed)

    def draw(shape, fan_in, scale=1.0):
        return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in) * scale).astype(np.float32)

    def zeros(width):
        return np.zeros(width, dtype=np.float32)

    edge, base = config.edge_kernel, config.base_channels
    weights = {
        "prologue": draw((1, edge, config.n_mels, base), edge * config.n_mels),
        "prologue_bias": zeros(base),
        "stages": [],
    }
    for stage, factor in enumerate(config.upsample):
        wide, narrow = config.width(stage), config.width(stage + 1)
        units = [
            {
                "dilated": draw((1, config.kernel, narrow, narrow), config.kernel * narrow),
                "dilated_bias": zeros(narrow),
                "pointwise": draw((1, 1, narrow, narrow), narrow, scale=0.1),
                "pointwise_bias": zeros(narrow),
            }
            for _ in config.dilations
        ]
        # Transposed filters are (height, width, out, in). Each output sample is
        # written by two input frames, so the fan-in is twice the input width.
        weights["stages"].append({
            "upsample": draw((1, 2 * factor, narrow, wide), 2 * wide),
            "upsample_bias": zeros(narrow),
            "units": units,
        })

    final = config.width(len(config.upsample))
    weights["epilogue"] = draw((1, edge, final, config.subbands), edge * final, scale=0.1)
    weights["epilogue_bias"] = zeros(config.subbands)
    return weights


def zero_states(config: VocoderConfig, batch: int = 1) -> list:
    """Every ring buffer at a real value of zero, the state an utterance starts from."""
    return [tf.zeros((batch, 1, frames, channels)) for frames, channels in state_frames(config)]


def _causal_conv(x, weight, bias, left, context: int, dilation: int):
    buffered = tf.concat([left, x], axis=2)
    y = tf.nn.conv2d(buffered, weight, strides=1, padding="VALID", dilations=[1, 1, dilation, 1])
    return y + bias, buffered[:, :, -context:, :]


def _causal_upsample(x, weight, bias, left, factor: int):
    """A transposed convolution that never looks ahead.

    With a kernel twice the stride, each input frame writes 2 * factor samples.
    Prepending the previous frame and keeping only the samples the current frames
    begin gives every output sample both frames that write it, and drops the tail
    that the next chunk writes again from its own state.
    """
    buffered = tf.concat([left, x], axis=2)
    shape = tf.shape(buffered)
    frames = shape[2]
    output_shape = tf.stack([shape[0], 1, (frames + 1) * factor, weight.shape[2]])
    y = tf.nn.conv2d_transpose(
        buffered, weight, output_shape, strides=[1, 1, factor, 1], padding="VALID"
    )
    return y[:, :, factor : frames * factor, :] + bias, buffered[:, :, -1:, :]


def forward(config: VocoderConfig, weights: dict, mels, states: list | None = None, tap=None):
    """Mel frames to subband audio. Pass states to stream; omit them for a segment.

    `mels` is (batch, 1, frames, n_mels) and the result is (batch, 1, frames * 40,
    subbands) after tanh. PQMF synthesis is not included: training applies it
    separately and export folds it into the graph.

    `tap(tensor, name)` is called at every point whose range INT8 has to cover,
    and its result replaces the tensor. A recording tap measures those ranges; a
    clipping tap bounds them. Without one the graph is unchanged.

    Returns (subbands, new_states).
    """
    tap = tap or (lambda x, name: x)
    frames = state_frames(config)
    if states is None:
        # tf.shape so training traces a dynamic batch, as the encoder does.
        batch = tf.shape(mels)[0]
        states = [tf.zeros(tf.stack([batch, 1, f, c])) for f, c in frames]
    new_states = []

    def conv(x, weight, bias, dilation):
        index = len(new_states)
        y, state = _causal_conv(x, weight, bias, states[index], frames[index][0], dilation)
        new_states.append(state)
        return y

    x = tap(conv(mels, weights["prologue"], weights["prologue_bias"], 1), "prologue")
    for stage_index, (factor, stage) in enumerate(zip(config.upsample, weights["stages"])):
        x, state = _causal_upsample(
            tf.nn.relu(x), stage["upsample"], stage["upsample_bias"], states[len(new_states)], factor
        )
        new_states.append(state)
        x = tap(x, f"stage{stage_index}/upsample")
        for unit_index, (dilation, unit) in enumerate(zip(config.dilations, stage["units"])):
            name = f"stage{stage_index}/unit{unit_index}"
            h = tap(conv(tf.nn.relu(x), unit["dilated"], unit["dilated_bias"], dilation), f"{name}/dilated")
            h = tf.nn.conv2d(tf.nn.relu(h), unit["pointwise"], strides=1, padding="VALID")
            h = tap(h + unit["pointwise_bias"], f"{name}/pointwise")
            x = tap(x + h, f"{name}/sum")
    x = tap(conv(tf.nn.relu(x), weights["epilogue"], weights["epilogue_bias"], 1), "epilogue")
    return tf.tanh(x), new_states


# Sized to sit alongside the ASR encoder rather than replace it. SINGLE_BAND is
# kept as the comparison that justifies the subbands: same audio, no filterbank.
SMALL = VocoderConfig(base_channels=256)
WIDE = VocoderConfig(base_channels=512)
SINGLE_BAND = VocoderConfig(base_channels=256, upsample=(8, 5, 4), subbands=1)

# Same weights as WIDE, so it resumes from a WIDE checkpoint. Its output is read
# as μ-law companded, which is what keeps quiet audio intact through 8 bits.
WIDE_MULAW = VocoderConfig(base_channels=512, mu=255)

ALL = {"small": SMALL, "wide": WIDE, "wide_mulaw": WIDE_MULAW, "single_band": SINGLE_BAND}
