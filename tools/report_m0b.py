"""Renders the M0b latency measurements."""

import json
import pathlib
import re

DATA = pathlib.Path("results/m0b_latency.jsonl")
OUT = pathlib.Path("results/m0b_latency.md")
FRAME_MS = 10
DEFAULT_CHUNK_FRAMES = 16


def chunk_ms(label: str) -> int:
    """Audio duration one invocation covers, read from the experiment label."""
    match = re.search(r"chunk(\d+)", label)
    frames = int(match.group(1)) if match else DEFAULT_CHUNK_FRAMES
    return frames * FRAME_MS


def main() -> None:
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]

    with OUT.open("w") as f:
        f.write("# M0b: per-invocation latency\n\n")
        f.write("Raspberry Pi 5, two Coral USB Accelerators on a powered USB 3 hub, ")
        f.write("libedgetpu1-std, tflite-runtime 2.14.0.\n")
        f.write("Chunk size is the audio each invocation covers.\n\n")
        f.write("| experiment | devices | chunk | p50 | p99 | cold | real-time factor | temp | throttled |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            devices = len(set(r["devices"])) if len(r["devices"]) > 1 else 1
            window = chunk_ms(r["label"])
            rtf = r["p50_ms"] / window
            f.write(
                f"| `{r['label']}` | {devices} | {window}ms | {r['p50_ms']:.2f}ms "
                f"| {r['p99_ms']:.2f}ms | {r['cold_ms']:.1f}ms | {rtf:.3f} "
                f"| {r['temp_after_c']}C | {r['throttled_after']} |\n"
            )
    print(OUT.read_text())


if __name__ == "__main__":
    main()
