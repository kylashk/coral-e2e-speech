"""Finds which layers of the vocoder INT8 quantisation damages.

The whole-model comparison says INT8 costs the vocoder most of its quality, but
not where. TensorFlow's quantisation debugger runs the float and quantised models
side by side and records each quantised tensor's error. This ranks tensors by
RMSE over quantisation step: ideal rounding gives about 0.29, and anything well
above that is clipping, or error carried in from earlier layers.
"""

import argparse
import csv
import io
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.vocoder import ALL
from export_vocoder import MODES, build, calibration, load_weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pqmf", choices=MODES, default="host")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--calibrate", default="train-clean-100")
    parser.add_argument("--calibration-utterances", type=int, default=8)
    parser.add_argument("--debug-subset", default="dev-clean")
    parser.add_argument("--debug-utterances", type=int, default=2)
    parser.add_argument("--out", default="results/m3_quantization_layers.csv")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    concrete, _ = build(config, weights, args.chunk_frames, args.pqmf)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = calibration(
        config, weights, args.calibrate, args.calibration_utterances, args.chunk_frames, args.pqmf
    )
    debugger = tf.lite.experimental.QuantizationDebugger(
        converter=converter,
        debug_dataset=calibration(
            config, weights, args.debug_subset, args.debug_utterances, args.chunk_frames, args.pqmf
        ),
    )
    debugger.run()

    buffer = io.StringIO()
    debugger.layer_statistics_dump(buffer)
    rows = list(csv.DictReader(io.StringIO(buffer.getvalue())))
    assert rows and {"scale", "mean_squared_error"} <= rows[0].keys(), (
        f"unexpected debugger columns: {list(rows[0].keys()) if rows else 'no rows'}"
    )
    for row in rows:
        scale = float(row["scale"])
        row["range"] = 255.0 * scale
        row["rmse_over_scale"] = np.sqrt(float(row["mean_squared_error"])) / scale if scale else 0.0
    rows.sort(key=lambda r: r["rmse_over_scale"], reverse=True)

    out = pathlib.Path(args.out)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} quantised tensors, written to {out}\n")
    print(f"{'rmse/scale':>10}  {'range':>9}  {'max abs err':>11}  op  tensor")
    for row in rows[: args.top]:
        print(f"{row['rmse_over_scale']:>10.2f}  {row['range']:>9.3f}  "
              f"{float(row['max_abs_error']):>11.4f}  {row['op_name']}  {row['tensor_name'][-60:]}")


if __name__ == "__main__":
    main()
