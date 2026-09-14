"""Turns log-mel into audio on the Coral, and checks what the accelerator produces.

Copy synthesis: a recording's own log-mel goes in and audio comes out, so the two
can be compared. Everything the host does runs on the Pi without TensorFlow: the
numpy frontend, μ-law expansion and streaming PQMF synthesis.

It makes two checks the reference-interpreter measurements in
results/m3_int8.md could not. The Edge TPU's fixed-point kernels differ slightly
from TFLite's CPU ones, so the accelerator's audio is compared sample for sample
with the CPU INT8 model's. And each chunk's whole host path, invoke through
synthesis, is timed against the 160ms of audio it produces.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.companding import expand
from coral_speech.data import ROOT, load_manifest
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, corpus_prior, log_mel
from coral_speech.runtime import StreamingSession
from coral_speech.synthesis import TAPS, StreamingSynthesis
from transcribe import make_interpreter


def mel_distance(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    return float(np.mean(np.abs(log_mel(a[:n]) - log_mel(b[:n]))))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    n = min(reference.size, estimate.size)
    return float(10 * np.log10(np.sum(reference[:n] ** 2) / np.sum((reference[:n] - estimate[:n]) ** 2)))


def vocode(session: StreamingSession, mels: np.ndarray, chunk_frames: int, mu: int):
    """Streams (frames, n_mels) normalised log-mel through one model.

    Returns the audio aligned with the recording, and per-chunk seconds spent in
    invoke and in the host's expansion and synthesis.
    """
    session.reset()
    synthesiser = StreamingSynthesis()
    pieces, invoke, host = [], [], []
    for start in range(0, mels.shape[0], chunk_frames):
        began = time.perf_counter()
        companded = session.push(mels[None, None, start : start + chunk_frames])[0, 0]
        invoked = time.perf_counter()
        pieces.append(synthesiser.push(expand(companded, mu) if mu else companded))
        invoke.append(invoked - began)
        host.append(time.perf_counter() - invoked)
    # Causal synthesis runs TAPS // 2 samples late; dropping them re-aligns.
    return np.concatenate(pieces)[TAPS // 2 :], np.array(invoke), np.array(host)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="compiled _edgetpu.tflite")
    parser.add_argument("--reference", help="the same INT8 model uncompiled, run on the CPU")
    parser.add_argument("--device", default="usb:0")
    parser.add_argument("--mu", type=int, default=255, help="0 for a model with linear output")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--utterances", type=int, default=16)
    parser.add_argument("--samples", type=int, default=3, help="utterances written as WAVs")
    parser.add_argument("--out", default="build/vocode")
    parser.add_argument("--results", default="results/m3_on_device.jsonl")
    args = parser.parse_args()

    accelerator = StreamingSession(make_interpreter(args.model, args.device))
    reference = StreamingSession(make_interpreter(args.reference, None)) if args.reference else None
    mean, variance = corpus_prior()
    rows = [r for r in load_manifest(args.subset) if r["duration"] >= 4.0]
    chosen = np.random.default_rng(0).choice(len(rows), args.utterances, replace=False)
    out = pathlib.Path(args.out) / pathlib.Path(args.model).stem
    out.mkdir(parents=True, exist_ok=True)

    records, invokes, hosts = [], [], []
    for position, index in enumerate(chosen):
        recording, rate = soundfile.read(ROOT / rows[index]["audio"], dtype="float32")
        assert rate == SAMPLE_RATE
        mels = (log_mel(recording) - mean) / np.sqrt(variance)
        mels = mels[: (mels.shape[0] // args.chunk_frames) * args.chunk_frames].astype(np.float32)

        audio, invoke, host = vocode(accelerator, mels, args.chunk_frames, args.mu)
        invokes.append(invoke)
        hosts.append(host)
        recording = recording[: audio.size]
        record = {"utterance": rows[index]["audio"], "edgetpu_vs_recording_mel": mel_distance(recording, audio)}
        written = [("recording", recording), ("edgetpu", audio)]
        if reference:
            cpu_audio, _, _ = vocode(reference, mels, args.chunk_frames, args.mu)
            record["cpu_int8_vs_recording_mel"] = mel_distance(recording, cpu_audio)
            record["edgetpu_vs_cpu_int8_mel"] = mel_distance(cpu_audio, audio)
            record["edgetpu_vs_cpu_int8_snr_db"] = snr_db(cpu_audio, audio)
            written.append(("cpu_int8", cpu_audio))
        records.append(record)
        print(f"  {position + 1:>2}/{len(chosen)}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in record.items() if k != "utterance"), flush=True)
        if position < args.samples:
            for name, samples in written:
                soundfile.write(out / f"{position}_{name}.wav", samples, SAMPLE_RATE)

    invoke_ms = np.concatenate(invokes) * 1000
    total_ms = invoke_ms + np.concatenate(hosts) * 1000
    budget_ms = args.chunk_frames * HOP_SAMPLES / SAMPLE_RATE * 1000
    summary = {
        "model": pathlib.Path(args.model).name,
        "utterances": len(records),
        **{k: round(float(np.mean([r[k] for r in records])), 4) for k in records[0] if k != "utterance"},
        "chunks": int(total_ms.size),
        "invoke_p50_ms": round(float(np.median(invoke_ms)), 2),
        "chunk_p50_ms": round(float(np.median(total_ms)), 2),
        "chunk_p99_ms": round(float(np.percentile(total_ms, 99)), 2),
        "chunk_max_ms": round(float(total_ms.max()), 2),
        "budget_ms": budget_ms,
        "missed_deadline": int((total_ms > budget_ms).sum()),
    }
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
