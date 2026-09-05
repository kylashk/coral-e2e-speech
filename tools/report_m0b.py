"""Renders the M0b latency measurements."""

import json
import pathlib

DATA = pathlib.Path("results/m0b_latency.jsonl")
OUT = pathlib.Path("results/m0b_latency.md")
CHUNK_MS = 160  # 16 frames at a 10ms hop


def main() -> None:
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]

    with OUT.open("w") as f:
        f.write("# M0b: per-invocation latency\n\n")
        f.write("Raspberry Pi 5, two Coral USB Accelerators on a powered USB 3 hub, ")
        f.write("libedgetpu1-std, tflite-runtime 2.14.0.\n")
        f.write(f"Each invocation processes a {CHUNK_MS}ms chunk of audio.\n\n")
        f.write("| experiment | devices | p50 | p99 | cold | real-time factor | temp | throttled |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            devices = len(set(r["devices"])) if len(r["devices"]) > 1 else 1
            rtf = r["p50_ms"] / CHUNK_MS
            f.write(
                f"| `{r['label']}` | {devices} | {r['p50_ms']:.2f}ms | {r['p99_ms']:.2f}ms "
                f"| {r['cold_ms']:.1f}ms | {rtf:.3f} | {r['temp_after_c']}C "
                f"| {r['throttled_after']} |\n"
            )
    print(OUT.read_text())


if __name__ == "__main__":
    main()
