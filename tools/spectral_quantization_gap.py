"""Measures what INT8 costs the spectral vocoder, against the float model with the same weights.

Both models end in the same numpy expansion and inverse transform
(`coral_speech.istft`), the one the Pi runs, so the difference between them is
quantisation alone. They run identical weights from identical states, so their
waveforms stay phase aligned and a signal-to-noise ratio between them means
something. The INT8 model runs on the TFLite reference interpreter; the Edge
TPU executes the same INT8 arithmetic.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import soundfile
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.frontend import SAMPLE_RATE, corpus_prior
from coral_speech.istft import StreamingInverse, unpack
from coral_speech.runtime import StreamingSession
from coral_speech.spectral import ALL, forward, pack
from export_spectral import load_weights
from export_vocoder import clipping_tap, utterance_mels
from vocoder_quantization_gap import mel_distance, snr_db


def to_audio(packed: np.ndarray) -> np.ndarray:
    """(frames, 3 * BINS) packed spectra to audio, through the host path the Pi runs."""
    inverse = StreamingInverse()
    return np.concatenate([inverse.push(*unpack(packed)), inverse.flush()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True, help="INT8 .tflite from export_spectral.py")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--evaluate", required=True, help="directory of 16kHz wavs, never the calibration set")
    parser.add_argument("--samples", type=int, default=3, help="utterances written as WAVs")
    parser.add_argument("--out", default="build/spectral_gap")
    parser.add_argument("--results", default="results/m3_spectral_quantization_gap.jsonl")
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    prior = corpus_prior()
    session = StreamingSession(tf.lite.Interpreter(model_path=args.model))
    out = pathlib.Path(args.out) / pathlib.Path(args.model).stem
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(pathlib.Path(args.evaluate).glob("*.wav"))
    assert paths, f"no wavs in {args.evaluate}"
    # A clipped export changes the float model too. Its limits sit beside it, and
    # the clipped float model is reported separately, so the cost of clipping and
    # the cost of INT8 do not blur into one number.
    limits_path = pathlib.Path(args.model).with_suffix(".clip.json")
    tap = clipping_tap(json.loads(limits_path.read_text())) if limits_path.exists() else None

    def float_audio_of(mels, float_tap):
        parts, _ = forward(config, weights, tf.constant(mels), return_parts=True, tap=float_tap)
        return to_audio(pack(*parts).numpy()[0, 0])

    records = []
    for position, path in enumerate(paths):
        mels, recording = utterance_mels(path, prior, args.chunk_frames)
        float_audio = float_audio_of(mels, None)
        int8_audio = to_audio(session.transcribe(mels, args.chunk_frames)[0])
        recording = recording[: float_audio.size]

        record = {
            "utterance": path.name,
            "float_vs_recording_mel": mel_distance(recording, float_audio),
            "int8_vs_recording_mel": mel_distance(recording, int8_audio),
            "int8_vs_float_mel": mel_distance(float_audio, int8_audio),
            "int8_vs_float_snr_db": snr_db(float_audio, int8_audio),
        }
        audios = [("recording", recording), ("float", float_audio), ("int8", int8_audio)]
        if tap:
            clipped_audio = float_audio_of(mels, tap)
            record["clipped_float_vs_recording_mel"] = mel_distance(recording, clipped_audio)
            record["clipped_float_vs_float_snr_db"] = snr_db(float_audio, clipped_audio)
            record["int8_vs_clipped_float_snr_db"] = snr_db(clipped_audio, int8_audio)
            audios.append(("float_clipped", clipped_audio))
        records.append(record)
        print(f"  {position + 1:>2}/{len(paths)}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in record.items() if k != "utterance"), flush=True)

        if position < args.samples:
            for name, audio in audios:
                soundfile.write(out / f"{position}_{name}.wav", audio, SAMPLE_RATE)

    summary = {
        "model": pathlib.Path(args.model).name,
        "checkpoint": args.checkpoint,
        "evaluate": args.evaluate,
        "utterances": len(records),
        **{key: round(float(np.mean([r[key] for r in records])), 4) for key in records[0] if key != "utterance"},
    }
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
