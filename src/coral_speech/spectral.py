"""A vocoder that predicts a spectrum per frame instead of generating samples.

The waveform generator in vocoder.py upsamples 5x, 4x then 2x with transposed
convolutions, so phase has to emerge from stacked upsamplers whose imaging
artifacts are themselves phase noise. Measured, its phase carries about as much
information as random phase (`results/m3_phase.md`).

This predicts log magnitude and a phase angle, as cosine and sine, for each of
257 bins of every 10ms frame, and a fixed inverse transform turns that into
audio. Phase becomes an output a loss can address. ADR 0010 records the
decision; ISTFTNet and Vocos are the precedents.

Everything runs at the 100Hz frame rate. The old generator did most of its
arithmetic at 4kHz and 16kHz, so the same width costs far less here.
"""

import dataclasses

import numpy as np
import tensorflow as tf

from coral_speech.frontend import HOP_SAMPLES, N_FFT, WINDOW_SAMPLES
from coral_speech.istft import BINS, LOG_CEIL, LOG_CENTRE, LOG_FLOOR, LOG_HALF_SPAN

# Where an untrained head starts: quiet, but not so quiet that it sits on the
# floor where the clamp would stop its gradient.
LOG_INIT = -5.0
# The cosine and sine heads are clamped here before tanh. tanh(4) is 0.9993,
# so this changes them by under 0.0007, and it narrows what INT8 has to cover
# from about 117 to 8: unclamped, the tanh input moved in steps of 0.45.
TANH_LIMIT = 4.0


@dataclasses.dataclass(frozen=True)
class SpectralConfig:
    """A causal stack of dilated residual blocks at frame rate, then three heads."""

    # Every frame of left context crosses USB as state on every call, so the
    # dilations buy 1.2 seconds of history rather than the 3.2 that doubling
    # them again would cost. A vocoder needs enough context to place a pitch
    # period, not enough to hear the previous sentence.
    channels: int = 256
    dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8)
    kernel: int = 5
    n_mels: int = 64

    def receptive_field(self) -> int:
        """Frames of history one output frame depends on."""
        return 1 + sum((self.kernel - 1) * dilation for dilation in self.dilations)

    def state_values(self) -> int:
        """Numbers carried between calls, one byte each in INT8."""
        return sum(state_frames(self)) * self.channels


def samples_for(frames: int) -> int:
    """Audio samples the inverse transform produces from this many frames."""
    return (frames - 1) * HOP_SAMPLES + WINDOW_SAMPLES


def parameter_count(config: SpectralConfig) -> dict[str, int]:
    counts = {"prologue": config.n_mels * config.channels + config.channels, "blocks": 0}
    for _ in config.dilations:
        counts["blocks"] += config.kernel * config.channels * config.channels + config.channels
        counts["blocks"] += config.channels * config.channels + config.channels
    counts["heads"] = 3 * (config.channels * BINS + BINS)
    counts["total"] = sum(counts.values())
    return counts


def _inverse_taps() -> np.ndarray:
    """The inverse transform and its overlap-add, as constant convolution taps.

    One frame's contribution to output sample t is the inverse real transform
    of its spectrum, windowed. That is linear in the real and imaginary parts,
    so the whole operation is a convolution with fixed taps: bin b contributes
    cos(2*pi*b*t/N) to the real part and -sin(...) to the imaginary one, scaled
    because a real transform stores only half the spectrum.
    """
    t = np.arange(WINDOW_SAMPLES)[:, None]
    b = np.arange(BINS)[None, :]
    angle = 2.0 * np.pi * b * t / N_FFT
    weight = np.full(BINS, 2.0)
    weight[0] = 1.0
    if N_FFT % 2 == 0:
        weight[-1] = 1.0
    window = tf.signal.inverse_stft_window_fn(HOP_SAMPLES)(WINDOW_SAMPLES, tf.float32).numpy()

    real = np.cos(angle) * weight / N_FFT * window[:, None]
    imaginary = -np.sin(angle) * weight / N_FFT * window[:, None]
    taps = np.concatenate([real, imaginary], axis=1).astype(np.float32)
    return taps[None, :, None, :]


# Built once, at import, where eager execution is available. Building it inside
# the graph would call .numpy() on a symbolic tensor and fail only under
# tf.function, which is to say only during training.
_INVERSE_KERNEL = tf.constant(_inverse_taps())


def inverse_kernel() -> tf.Tensor:
    return _INVERSE_KERNEL


def inverse_transform(packed: tf.Tensor) -> tf.Tensor:
    """(batch, 1, frames, 2 * BINS) of real then imaginary parts to (batch, 1, samples, 1)."""
    frames = int(packed.shape[2])
    batch = tf.shape(packed)[0]
    output_shape = tf.stack([batch, 1, samples_for(frames), 1])
    return tf.nn.conv2d_transpose(
        packed, inverse_kernel(), output_shape=output_shape,
        strides=[1, 1, HOP_SAMPLES, 1], padding="VALID",
    )


def state_frames(config: SpectralConfig) -> list[int]:
    """Left context each convolution carries, in call order."""
    return [(config.kernel - 1) * dilation for dilation in config.dilations]


def init_weights(config: SpectralConfig, seed: int = 0) -> dict:
    """He-scaled weights. The heads start small so an untrained model is quiet, not loud."""
    rng = np.random.default_rng(seed)

    def draw(shape, fan_in, scale=1.0):
        return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in) * scale).astype(np.float32)

    channels = config.channels
    weights = {
        "prologue": draw((1, 1, config.n_mels, channels), config.n_mels),
        "prologue_bias": np.zeros(channels, dtype=np.float32),
        "blocks": [
            {
                "dilated": draw((1, config.kernel, channels, channels), config.kernel * channels),
                "dilated_bias": np.zeros(channels, dtype=np.float32),
                "pointwise": draw((1, 1, channels, channels), channels, scale=0.1),
                "pointwise_bias": np.zeros(channels, dtype=np.float32),
            }
            for _ in config.dilations
        ],
    }
    for name in ("magnitude", "cosine", "sine"):
        weights[name] = draw((1, 1, channels, BINS), channels, scale=0.1)
        weights[f"{name}_bias"] = np.zeros(BINS, dtype=np.float32)
    return weights


def zero_states(config: SpectralConfig, batch: int = 1) -> list:
    return [tf.zeros((batch, 1, frames, config.channels)) for frames in state_frames(config)]


def forward(config: SpectralConfig, weights: dict, mels, states: list | None = None,
            return_parts: bool = False, tap=None):
    """Mel frames to a packed spectrum. Pass states to stream; omit them for a segment.

    `mels` is (batch, 1, frames, n_mels). The result is (batch, 1, frames,
    2 * BINS), real parts then imaginary, ready for inverse_transform, unless
    return_parts asks for (log magnitude, cosine, sine) instead.

    The magnitude head emits a logarithm because 8 bits spent linearly on
    magnitude destroy quiet detail: 1.42 mel against 0.016 for the logarithm
    (`results/m3_phase.md`). Expanding it needs `exp`, which the compiler does
    not map, so the host expands before inverting, as mu-law expansion already
    happens there.

    `tap(tensor, name)` is called at every point of the residual stream whose
    range INT8 has to cover, and its result replaces the tensor. A recording tap
    measures those ranges; a clipping tap bounds them. The heads need no tap:
    their clamps already bound them. Without one the graph is unchanged.
    """
    tap = tap or (lambda x, name: x)
    contexts = state_frames(config)
    if states is None:
        batch = tf.shape(mels)[0]
        states = [tf.zeros(tf.stack([batch, 1, frames, config.channels])) for frames in contexts]
    new_states = []

    def conv(x, kernel, dilation=1):
        return tf.nn.conv2d(x, kernel, strides=1, padding="VALID", dilations=[1, 1, dilation, 1])

    x = tap(conv(mels, weights["prologue"]) + weights["prologue_bias"], "prologue")
    for index, (dilation, block) in enumerate(zip(config.dilations, weights["blocks"])):
        buffered = tf.concat([states[index], tf.nn.relu(x)], axis=2)
        new_states.append(buffered[:, :, buffered.shape[2] - contexts[index] :, :])
        h = tap(conv(buffered, block["dilated"], dilation) + block["dilated_bias"],
                f"block{index}/dilated")
        h = tap(conv(tf.nn.relu(h), block["pointwise"]) + block["pointwise_bias"],
                f"block{index}/pointwise")
        x = tap(x + h, f"block{index}/sum")

    activation = tf.nn.relu(x)

    def head(name):
        return conv(activation, weights[name]) + weights[f"{name}_bias"]

    # tanh bounds the angle components to the unit square, which is the range
    # INT8 covers without clipping. They are not normalised to the unit circle:
    # the magnitude head owns the scale.
    log_magnitude = tf.clip_by_value(head("magnitude") + LOG_INIT, LOG_FLOOR, LOG_CEIL)
    cosine, sine = (
        tf.tanh(tf.clip_by_value(head(name), -TANH_LIMIT, TANH_LIMIT)) for name in ("cosine", "sine")
    )
    if return_parts:
        return (log_magnitude, cosine, sine), new_states

    magnitude = tf.exp(log_magnitude)
    return tf.concat([magnitude * cosine, magnitude * sine], axis=3), new_states


def pack(log_magnitude, cosine, sine):
    """The three heads as one tensor whose every channel spans [-1, 1], for export.

    One output keeps the runtime's single-output session, and one INT8 tensor
    has one scale. Mapping the log magnitude's clamp range onto [-1, 1], where
    tanh already puts cosine and sine, gives it the same step it would get as a
    tensor of its own. `istft.unpack` inverts this on the host.
    """
    scaled = (log_magnitude - LOG_CENTRE) / LOG_HALF_SPAN
    return tf.concat([scaled, cosine, sine], axis=3)


# Sized to sit beside the ASR encoder, as the waveform vocoder was. TINY exists
# so the training path can be exercised on a CPU: TensorFlow has no gradient for
# dilated convolutions there, and every dilation here is 1.
SMALL = SpectralConfig(channels=128)
WIDE = SpectralConfig(channels=256)
TINY = SpectralConfig(channels=32, dilations=(1, 1))
ALL = {"small": SMALL, "wide": WIDE, "tiny": TINY}
