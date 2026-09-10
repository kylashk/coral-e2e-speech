"""Checks a vocoder shape against the accelerator before any training is paid for.

Three questions, and they fail in different ways. Weights that do not fit in
on-chip SRAM get re-streamed over USB on every call. Streaming state crosses USB
in both directions on every call whatever the weights do. Arithmetic that
outruns the accelerator misses the deadline no matter how small the model is,
and a vocoder is the first model in this project where that is in doubt: it
produces 16,000 samples a second where the encoder consumes 100 frames.

The encoder column is the anchor. Its arithmetic rate is computed the same way
here, and it was measured on hardware at 4.65ms per 80ms chunk, so the ratio
turns an unfamiliar number into a familiar one.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.configs import DUAL_TPU
from coral_speech.vocoder import ALL, SAMPLE_RATE, macs_per_sample, parameter_count, state_bytes

SRAM_PER_TPU = 8 * 1024 * 1024
USABLE_FRACTION = 0.85
FRAME_RATE = 100.0
ENCODER_MEASURED_FRACTION = 4.65 / 80.0
OUT = pathlib.Path("results/vocoder_budget.md")


def encoder_macs_per_second(config) -> float:
    """The same count for the ASR encoder, so the vocoder has something to sit beside."""
    rate, channels_in, total = FRAME_RATE, config.n_mels, 0.0
    for block in config.blocks:
        block_in = channels_in
        for _ in range(block.repeats):
            rate /= block.stride
            total += (block.kernel * channels_in + channels_in * block.channels) * rate
            channels_in = block.channels
        if block.stride == 1:
            total += block_in * block.channels * rate
    total += channels_in * config.proj_dim * rate
    total += config.proj_dim * config.vocab * rate
    return total


def main() -> None:
    encoder_rate = encoder_macs_per_second(DUAL_TPU)
    budget = SRAM_PER_TPU * USABLE_FRACTION

    lines = ["# Vocoder budget estimates\n\n"]
    lines.append(f"On-chip SRAM {SRAM_PER_TPU // 1024 // 1024}MB per accelerator, ")
    lines.append(f"assuming {USABLE_FRACTION:.0%} usable for weights. Audio at ")
    lines.append(f"{SAMPLE_RATE // 1000}kHz.\n\n")
    lines.append("| config | subbands | params | INT8 weights | fits 1 TPU | state/call |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for name, config in ALL.items():
        config.check()
        weights = parameter_count(config)["total"]
        lines.append(
            f"| `{name}` | {config.subbands} | {weights / 1e6:.2f}M "
            f"| {weights / 1024 / 1024:.2f}MiB "
            f"| {'yes' if weights <= budget else 'no'} "
            f"| {state_bytes(config) / 1024:.1f}KiB |\n"
        )

    lines.append("\n## Can it keep up\n\n")
    lines.append("The last column projects the encoder's measured ")
    lines.append(f"{ENCODER_MEASURED_FRACTION:.1%} of real time by the ratio of arithmetic. ")
    lines.append("It assumes the accelerator is throughput bound, which the encoder is not, ")
    lines.append("so treat it as a floor rather than a forecast.\n\n")
    lines.append("| model | MACs per audio sample | MMAC/s | vs encoder | projected real time |\n")
    lines.append("|---|---|---|---|---|\n")
    lines.append(
        f"| ASR encoder `dual_tpu` | | {encoder_rate / 1e6:.0f} | 1.0x "
        f"| {ENCODER_MEASURED_FRACTION:.1%} measured |\n"
    )
    for name, config in ALL.items():
        rate = macs_per_sample(config) * SAMPLE_RATE
        ratio = rate / encoder_rate
        lines.append(
            f"| `{name}` | {macs_per_sample(config):,} | {rate / 1e6:.0f} "
            f"| {ratio:.2f}x | {ratio * ENCODER_MEASURED_FRACTION:.1%} |\n"
        )

    lines.append("\n## Where the parameters go\n\n")
    lines.append("| config | prologue | upsample | residual | epilogue |\n|---|---|---|---|---|\n")
    for name, config in ALL.items():
        counts = parameter_count(config)
        cells = " | ".join(
            f"{counts[k] / 1e6:.2f}M" for k in ["prologue", "upsample", "residual", "epilogue"]
        )
        lines.append(f"| `{name}` | {cells} |\n")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(lines))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
