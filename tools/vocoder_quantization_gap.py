"""Measures what INT8 costs the vocoder, against the float model with the same weights.

INT8 against float is the comparison that matters, not either against the
recording: the float model's own errors are a training question, and both models
share them. Because the two run identical weights from identical states, their
waveforms stay phase aligned, so a waveform signal-to-noise ratio between them
means something here that it cannot against the recording.

The INT8 model runs on the TFLite reference interpreter. The Edge TPU executes
the same INT8 arithmetic, so this measures quantisation, not hardware.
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
from coral_speech import pqmf
from coral_speech.companding import expand
from coral_speech.data import ROOT, load_manifest
from coral_speech.frontend import SAMPLE_RATE, corpus_prior, log_mel
from coral_speech.runtime import StreamingSession
from coral_speech.vocoder import ALL
from export_vocoder import MODES, clipping_tap, load_weights, streaming_steps, utterance_mels


def to_audio(output: np.ndarray, mode: str, mu: int) -> np.ndarray:
    """Concatenated chunk outputs as 16kHz audio aligned with the recording.

    The in-graph filterbank is causal and TAPS // 2 samples late. The host runs
    the centred filterbank, which is not, after expanding companded output.
    """
    if mode == "host":
        subbands = (expand(output, mu) if mu else output).astype(np.float32)
        return pqmf.synthesis(tf.constant(subbands)).numpy()[0, 0, :, 0]
    return output[0, 0, pqmf.TAPS // 2 :, 0]


def mel_distance(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    return float(np.mean(np.abs(log_mel(a[:n]) - log_mel(b[:n]))))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    n = min(reference.size, estimate.size)
    error = reference[:n] - estimate[:n]
    return float(10 * np.log10(np.sum(reference[:n] ** 2) / np.sum(error**2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True, help="INT8 .tflite from export_vocoder.py")
    parser.add_argument("--pqmf", choices=MODES, default="graph")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--utterances", type=int, default=16)
    parser.add_argument("--samples", type=int, default=3, help="utterances written as WAVs")
    parser.add_argument("--out", default="build/vocoder_gap")
    parser.add_argument("--results", default="results/m3_quantization_gap.jsonl")
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    prior = corpus_prior()
    rows = [r for r in load_manifest(args.subset) if r["duration"] >= 4.0]
    chosen = np.random.default_rng(0).choice(len(rows), args.utterances, replace=False)
    session = StreamingSession(tf.lite.Interpreter(model_path=args.model))
    out = pathlib.Path(args.out) / pathlib.Path(args.model).stem
    out.mkdir(parents=True, exist_ok=True)
    # A clipped export changes the float model too. Its limits sit beside it, and
    # the clipped float model is reported separately, so the cost of clipping and
    # the cost of INT8 do not blur into one number.
    limits_path = pathlib.Path(args.model).with_suffix(".clip.json")
    tap = clipping_tap(json.loads(limits_path.read_text())) if limits_path.exists() else None

    def float_audio_of(mels, float_tap):
        steps = streaming_steps(config, weights, mels, args.chunk_frames, args.pqmf, float_tap)
        return to_audio(np.concatenate([o for _, o in steps], axis=2), args.pqmf, config.mu)

    records = []
    for position, index in enumerate(chosen):
        row = rows[index]
        mels, recording = utterance_mels(ROOT / row["audio"], prior, args.chunk_frames)
        float_audio = float_audio_of(mels, None)
        int8_audio = to_audio(session.transcribe(mels, args.chunk_frames)[:, None], args.pqmf, config.mu)
        recording = recording[: float_audio.size]

        record = {
            "utterance": row["audio"],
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
            audios.append(("float_clipped", clipped_audio))
        records.append(record)
        print(f"  {position + 1:>2}/{len(chosen)}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in record.items() if k != "utterance"), flush=True)

        if position < args.samples:
            for name, audio in audios:
                soundfile.write(out / f"{position}_{name}.wav", audio, SAMPLE_RATE)

    summary = {
        "model": pathlib.Path(args.model).name,
        "checkpoint": args.checkpoint,
        "pqmf": args.pqmf,
        "utterances": len(records),
        **{key: round(float(np.mean([r[key] for r in records])), 4) for key in records[0] if key != "utterance"},
    }
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
