"""Checks a config against the accelerator's memory before a training run is spent on it.

Two limits matter and they are unrelated. Weights must fit in on-chip SRAM or
the accelerator re-streams them over USB on every inference. Streaming state
crosses USB on every call in both directions, so it sits directly on the latency
critical path regardless of how small the weights are.

The compiler reports the true on-chip figure. This is the fast estimate used
while iterating on a shape.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.configs import ALL
from coral_speech.encoder import parameter_count, state_shapes

SRAM_PER_TPU = 8 * 1024 * 1024
USABLE_FRACTION = 0.85  # the compiler's executable shares the same SRAM
FRAME_MS = 10
OUT = pathlib.Path("results/budget.md")


def state_bytes(config) -> int:
    return sum(shape[2] * shape[3] for shape in state_shapes(config))


def hybrid_state_bytes(config) -> tuple[int, int, int]:
    """State for a hybrid encoder: same subsampling, attention replacing the depth.

    The comparison has to be like for like. A KV cache is held per attention
    layer exactly as convolution state is held per sub-block, and the window has
    to match the convolution stack's receptive field or the two models are not
    seeing the same context.
    """
    window = config.receptive_field() // config.total_stride()
    conv_part = sum(
        block.context() * channels_in
        for block, channels_in in _strided_inputs(config)
    )
    layers = sum(block.repeats for block in config.blocks if block.stride == 1)
    kv_part = sum(
        2 * window * block.channels
        for block in config.blocks
        if block.stride == 1
        for _ in range(block.repeats)
    )
    return conv_part, kv_part, layers


def _strided_inputs(config):
    channels_in = config.n_mels
    for block in config.blocks:
        for _ in range(block.repeats):
            if block.stride != 1:
                yield block, channels_in
            channels_in = block.channels


def main() -> None:
    lines = ["# Encoder budget estimates\n"]
    lines.append(f"On-chip SRAM {SRAM_PER_TPU // 1024 // 1024}MB per accelerator, ")
    lines.append(f"assuming {USABLE_FRACTION:.0%} usable for weights.\n\n")
    lines.append("| config | params | INT8 weights | fits 1 TPU | fits 2 TPUs | stride | context | state/call |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")

    for name, config in ALL.items():
        counts = parameter_count(config)
        weights = counts["total"]
        budget = SRAM_PER_TPU * USABLE_FRACTION
        context_ms = config.receptive_field() * FRAME_MS
        lines.append(
            f"| `{name}` | {weights / 1e6:.2f}M | {weights / 1024 / 1024:.2f}MiB "
            f"| {'yes' if weights <= budget else 'no'} "
            f"| {'yes' if weights <= 2 * budget else 'no'} "
            f"| {config.total_stride()}x | {context_ms / 1000:.2f}s "
            f"| {state_bytes(config) / 1024:.1f}KiB |\n"
        )

    lines.append("\n## Where the parameters go\n\n| config | " + " | ".join(
        ["depthwise", "pointwise", "residual", "projection", "output"]) + " |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for name, config in ALL.items():
        counts = parameter_count(config)
        cells = " | ".join(
            f"{counts[k] / 1e6:.2f}M" for k in
            ["depthwise", "pointwise", "residual", "projection", "output"])
        lines.append(f"| `{name}` | {cells} |\n")

    lines.append("\n## Streaming state against a hybrid attention encoder\n\n")
    lines.append("State crosses USB twice per call, in and out. The alternative keeps the same\n")
    lines.append("convolutional subsampling and replaces the depth with attention, with a window\n")
    lines.append("matched to the convolution stack's receptive field.\n\n")
    lines.append("| config | all-conv state | hybrid state | attention layers | ratio |\n")
    lines.append("|---|---|---|---|---|\n")
    for name, config in ALL.items():
        conv = state_bytes(config)
        subsample, kv, layers = hybrid_state_bytes(config)
        hybrid = subsample + kv
        lines.append(
            f"| `{name}` | {conv / 1024:.1f}KiB | {hybrid / 1024:.1f}KiB "
            f"| {layers} | {hybrid / conv:.1f}x |\n"
        )

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(lines))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
