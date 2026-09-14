"""Separates the vocoder's INT8 output resolution from its INT8 arithmetic.

After clipping, INT8 damage still concentrates in quiet frames: mel distance to
the recording is about 2.6 in the quieter half of frames against 1.3 in the
louder half. The output itself is a likely reason. Subbands leave tanh in [-1, 1]
and get 256 levels at one scale, so a passage at 1% of full scale spans about
three of them.

This runs the float model and quantises only its output, to the INT8 model's own
output scale. Every internal activation stays float, so whatever damage appears
is resolution alone. The full INT8 model on the same utterances is the other
bound.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech import pqmf
from coral_speech.companding import expand
from coral_speech.data import ROOT, load_manifest
from coral_speech.frontend import corpus_prior, log_mel
from coral_speech.runtime import StreamingSession
from coral_speech.vocoder import ALL
from export_vocoder import clipping_tap, load_weights, streaming_steps, utterance_mels


def loud_quiet_distance(recording: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """Mean log-mel distance over the louder half of frames, the quieter half, and all."""
    n = min(recording.size, audio.size)
    reference, generated = log_mel(recording[:n]), log_mel(audio[:n])
    energy = reference.mean(axis=1)
    loud = energy > np.median(energy)
    distance = np.abs(reference - generated).mean(axis=1)
    return np.array([distance[loud].mean(), distance[~loud].mean(), distance.mean()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True, help="INT8 export with --pqmf host")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--utterances", type=int, default=16)
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    prior = corpus_prior()
    limits_path = pathlib.Path(args.model).with_suffix(".clip.json")
    tap = clipping_tap(json.loads(limits_path.read_text())) if limits_path.exists() else None

    interpreter = tf.lite.Interpreter(model_path=args.model)
    session = StreamingSession(interpreter)
    scale, zero_point = session.outputs[0]["quantization"]
    print(f"output scale {scale:.5f}, zero point {zero_point}, so full scale spans "
          f"{2 / scale:.0f} levels")

    rows = [r for r in load_manifest(args.subset) if r["duration"] >= 4.0]
    chosen = np.random.default_rng(0).choice(len(rows), args.utterances, replace=False)

    def synthesise(subbands):
        if config.mu:
            subbands = expand(subbands, config.mu)
        return pqmf.synthesis(tf.constant(subbands.astype(np.float32))).numpy()[0, 0, :, 0]

    totals = {"float": [], "output resolution only": [], "full INT8": []}
    for index in chosen:
        mels, recording = utterance_mels(ROOT / rows[index]["audio"], prior, args.chunk_frames)
        subbands = np.concatenate(
            [o for _, o in streaming_steps(config, weights, mels, args.chunk_frames, "host", tap)], axis=2
        )
        levels = np.clip(np.round(subbands / scale) + zero_point, -128, 127)
        resolution_only = (levels - zero_point) * scale
        int8 = session.transcribe(mels, args.chunk_frames)[:, None]

        totals["float"].append(loud_quiet_distance(recording, synthesise(subbands)))
        totals["output resolution only"].append(loud_quiet_distance(recording, synthesise(resolution_only)))
        totals["full INT8"].append(loud_quiet_distance(recording, synthesise(int8)))

    print(f"\n{len(chosen)} utterances, mel distance to the recording")
    print(f"{'':>24} {'loud half':>10} {'quiet half':>11} {'all':>6}")
    for name, values in totals.items():
        loud, quiet, overall = np.mean(values, axis=0)
        print(f"{name:>24} {loud:>10.3f} {quiet:>11.3f} {overall:>6.3f}")


if __name__ == "__main__":
    main()
