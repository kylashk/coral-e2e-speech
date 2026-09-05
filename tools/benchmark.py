"""Measures per-invocation latency of compiled models on the accelerators.

What this measures is wall-clock time for a whole host round trip: writing every
input tensor, invoking, and reading every output back. That is the number a
streaming pipeline actually pays, and on a USB accelerator it is dominated by
transfer and protocol rather than by arithmetic.

Inputs are filled once with random INT8 and reused. Feeding real ring buffers
back would change the numbers by a host memcpy, which is nanoseconds. This tool
answers a latency question, not a correctness one.
"""

import argparse
import json
import pathlib
import statistics
import subprocess
import time

import numpy as np
from tflite_runtime.interpreter import Interpreter, load_delegate

EDGETPU_LIB = "libedgetpu.so.1"


def throttled() -> str:
    try:
        out = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip().split("=")[-1]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def temperature() -> float:
    try:
        return int(pathlib.Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return float("nan")


class Runner:
    """One compiled model bound to one accelerator."""

    def __init__(self, path: str, device: str):
        self.path = pathlib.Path(path)
        self.device = device
        self.interpreter = Interpreter(
            model_path=str(path),
            experimental_delegates=[load_delegate(EDGETPU_LIB, {"device": device})],
        )
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.outputs = self.interpreter.get_output_details()

        rng = np.random.default_rng(0)
        self.buffers = [
            rng.integers(-128, 127, size=d["shape"], dtype=np.int8) for d in self.inputs
        ]

    def invoke(self) -> None:
        for detail, buffer in zip(self.inputs, self.buffers):
            self.interpreter.set_tensor(detail["index"], buffer)
        self.interpreter.invoke()
        for detail in self.outputs:
            self.interpreter.get_tensor(detail["index"])


def measure(step, runs: int, warmup: int) -> dict:
    first = time.perf_counter()
    step()
    cold_ms = (time.perf_counter() - first) * 1000

    for _ in range(warmup):
        step()

    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        step()
        samples.append((time.perf_counter() - start) * 1000)

    samples.sort()
    return {
        "cold_ms": round(cold_ms, 3),
        "p50_ms": round(statistics.median(samples), 3),
        "p90_ms": round(samples[int(0.90 * len(samples))], 3),
        "p99_ms": round(samples[int(0.99 * len(samples))], 3),
        "mean_ms": round(statistics.fmean(samples), 3),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True,
                        help="compiled model; repeat twice to run a two stage pipeline")
    parser.add_argument("--device", action="append", default=None,
                        help="usb:0 or usb:1, one per model")
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", default="results/m0b_latency.jsonl")
    args = parser.parse_args()

    devices = args.device or [f"usb:{i}" for i in range(len(args.model))]
    if len(devices) != len(args.model):
        parser.error("give one --device per --model")

    runners = [Runner(m, d) for m, d in zip(args.model, devices)]

    def step():
        for runner in runners:
            runner.invoke()

    before_temp, before_throttle = temperature(), throttled()
    result = measure(step, args.runs, args.warmup)
    result.update(
        label=args.label,
        models=[pathlib.Path(m).name for m in args.model],
        devices=devices,
        bytes_in=sum(int(np.prod(d["shape"])) for r in runners for d in r.inputs),
        bytes_out=sum(int(np.prod(d["shape"])) for r in runners for d in r.outputs),
        temp_before_c=round(before_temp, 1),
        temp_after_c=round(temperature(), 1),
        throttled_before=before_throttle,
        throttled_after=throttled(),
    )

    out = pathlib.Path(args.out)
    out.parent.mkdir(exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"{args.label:<34} p50 {result['p50_ms']:7.2f}ms  p99 {result['p99_ms']:7.2f}ms  "
          f"cold {result['cold_ms']:8.2f}ms  {result['temp_after_c']}C {result['throttled_after']}")


if __name__ == "__main__":
    main()
