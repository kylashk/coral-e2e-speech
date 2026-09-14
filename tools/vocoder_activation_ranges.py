"""Measures where the vocoder's activations actually sit, not just their extremes.

The per-layer quantisation debugger found every tensor rounding at the ideal
error for its scale, yet INT8 loses most of the audio. Those two facts fit if the
scales are set by rare extreme values: when a tensor's range is 246 but nearly all
of its values lie within a few units of zero, a step of about one unit is ideal
rounding and still wipes out the signal.

This streams real audio through the float TFLite model with every intermediate
tensor preserved, and records percentiles of each op's output, so the range INT8
must cover can be set against where the values are.
"""

import argparse
import csv
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import ROOT, load_manifest
from coral_speech.frontend import corpus_prior
from coral_speech.runtime import StreamingSession
from coral_speech.vocoder import ALL
from export_vocoder import MODES, build, load_weights, utterance_mels

BINS = np.logspace(-6, 5, 441)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pqmf", choices=MODES, default="host")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--utterances", type=int, default=4)
    parser.add_argument("--out", default="results/m3_activation_ranges.csv")
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    concrete, _ = build(config, weights, args.chunk_frames, args.pqmf)
    model = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()
    interpreter = tf.lite.Interpreter(model_content=model, experimental_preserve_all_tensors=True)
    session = StreamingSession(interpreter)

    names = {d["index"]: d["name"] for d in interpreter.get_tensor_details()}
    outputs = [(op["op_name"], index) for op in interpreter._get_ops_details() for index in op["outputs"]]
    histograms = {index: np.zeros(len(BINS) + 1, dtype=np.int64) for _, index in outputs}
    maxima = {index: 0.0 for _, index in outputs}

    rows = load_manifest(args.subset)
    prior = corpus_prior()
    for index in np.random.default_rng(1).choice(len(rows), args.utterances, replace=False):
        mels, _ = utterance_mels(ROOT / rows[index]["audio"], prior, args.chunk_frames)
        session.reset()
        for start in range(0, mels.shape[2], args.chunk_frames):
            session.push(mels[:, :, start : start + args.chunk_frames])
            for _, tensor in outputs:
                values = np.abs(interpreter.get_tensor(tensor)).ravel()
                histograms[tensor] += np.bincount(np.searchsorted(BINS, values), minlength=len(BINS) + 1)
                maxima[tensor] = max(maxima[tensor], float(values.max()))

    def percentile(counts, q):
        position = np.searchsorted(np.cumsum(counts), q * counts.sum())
        return float(BINS[min(position, len(BINS) - 1)])

    records = []
    for op, tensor in outputs:
        counts = histograms[tensor]
        p999 = percentile(counts, 0.999)
        records.append({
            "op": op, "tensor": names[tensor], "max_abs": maxima[tensor],
            "p50_abs": percentile(counts, 0.5), "p99_abs": percentile(counts, 0.99),
            "p99_9_abs": p999, "max_over_p99_9": maxima[tensor] / max(p999, 1e-9),
        })
    records.sort(key=lambda r: r["max_abs"], reverse=True)

    out = pathlib.Path(args.out)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"{len(records)} op outputs, written to {out}\n")
    print(f"{'max':>9} {'p99.9':>9} {'p99':>9} {'p50':>9} {'max/p99.9':>9}  op  tensor")
    for r in records[:30]:
        print(f"{r['max_abs']:>9.3f} {r['p99_9_abs']:>9.3f} {r['p99_abs']:>9.3f} {r['p50_abs']:>9.4f} "
              f"{r['max_over_p99_9']:>9.1f}  {r['op']}  {r['tensor'][-50:]}")


if __name__ == "__main__":
    main()
