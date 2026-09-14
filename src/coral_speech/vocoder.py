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
    pqmf_taps: int = 64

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
    """Left context every layer must carry, as (frames, channels) at its own rate.

    The accelerator has no variable operations, so this crosses USB on every
    call in both directions exactly as the encoder's ring buffers do.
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
    shapes.append((config.pqmf_taps // config.subbands - 1, config.subbands))
    return shapes


def state_bytes(config: VocoderConfig) -> int:
    return sum(frames * channels for frames, channels in state_frames(config))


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


# Sized to sit alongside the ASR encoder rather than replace it. SINGLE_BAND is
# kept as the comparison that justifies the subbands: same audio, no filterbank.
SMALL = VocoderConfig(base_channels=256)
WIDE = VocoderConfig(base_channels=512)
SINGLE_BAND = VocoderConfig(base_channels=256, upsample=(8, 5, 4), subbands=1)

ALL = {"small": SMALL, "wide": WIDE, "single_band": SINGLE_BAND}
