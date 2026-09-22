"""Speech in, text, speech out: hear a recording, transcribe it, and say it back.

The input is played in 80ms blocks at the speed it was spoken, and the ASR
encoder transcribes it on both Corals, as in duplex.py. When the input ends,
the transcript goes to a text-to-speech stand-in, Inflect-Micro-v2 on the Pi's
CPU (`tools/inflect_server.py`). Its audio becomes log-mel and then speech
again through the spectral vocoder on the first Coral.

Inflect stands in for a text-to-mel model that does not exist yet (M4), so its
stage is the one part of this chain that is not on the accelerators. The reply
repeats the transcript, so recognition errors are audible in the output.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import sentencepiece as spm
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import ROOT, load_manifest
from coral_speech.decode import word_error_rate
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, corpus_prior, log_mel
from coral_speech.lm import NgramLM
from coral_speech.runtime import StreamingPipeline, StreamingSession
from coral_speech.stream import FrameAssembler, LiveSpectralVocoder, LiveTranscriber, paced_blocks
from coral_speech.text import speakable
from transcribe import make_interpreter


def start_speaker(args, out_dir: pathlib.Path):
    """Starts the Inflect stand-in and waits until it is loaded and warm."""
    server = subprocess.Popen(
        [args.tts_python, args.tts_server, "--model-dir", args.tts_model_dir,
         "--out-dir", str(out_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    ready = json.loads(server.stdout.readline())
    assert ready.get("ready"), f"the speech stand-in did not start: {ready}"
    return server, ready["load_seconds"]


def speak(server, name: str, text: str) -> dict:
    server.stdin.write(json.dumps({"id": name, "text": text}) + "\n")
    server.stdin.flush()
    return json.loads(server.stdout.readline())


def mel_distance(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    return float(np.mean(np.abs(log_mel(a[:n]) - log_mel(b[:n]))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-model", action="append", required=True, help="segment 0, then segment 1")
    parser.add_argument("--asr-device", action="append", help="defaults to usb:0 then usb:1")
    parser.add_argument("--vocoder-model", required=True, help="spectral vocoder, co-compiled with segment 0")
    parser.add_argument("--vocoder-device", default="usb:0")
    parser.add_argument("--wav", help="16kHz mono file; otherwise --index picks from --subset")
    parser.add_argument("--reference-text", default="", help="transcript of --wav, for word error rate")
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--index", type=int, default=1500)
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--lm", default="assets/lm/pieces4.pkl")
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--asr-chunk", type=int, default=8)
    parser.add_argument("--vocoder-chunk", type=int, default=16)
    parser.add_argument("--blank", type=int, default=1023)
    parser.add_argument("--tts-python", default=os.path.expanduser("~/inflect-onnx-venv/bin/python"))
    parser.add_argument("--tts-server", default="tools/inflect_server.py")
    parser.add_argument("--tts-model-dir", default=os.path.expanduser("~/Inflect-Micro-v2-ONNX"))
    parser.add_argument("--out", default="build/a2a_out")
    parser.add_argument("--results", default="results/m3_a2a.jsonl")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Started before anything is timed, so its load is reported on its own.
    server, load_seconds = start_speaker(args, out / "tts")

    devices = args.asr_device or [f"usb:{i}" for i in range(len(args.asr_model))]
    assert len(devices) == len(args.asr_model), "give one --asr-device per --asr-model"
    prior = corpus_prior()
    transcriber = LiveTranscriber(
        StreamingPipeline([StreamingSession(make_interpreter(m, d)) for m, d in zip(args.asr_model, devices)]),
        spm.SentencePieceProcessor(model_file=args.tokenizer),
        args.asr_chunk,
        args.blank,
        lm=NgramLM.load(args.lm) if args.beam else None,
        beam_width=args.beam,
        alpha=args.alpha,
        beta=args.beta,
        prior=prior,
    )
    vocoder = LiveSpectralVocoder(
        StreamingSession(make_interpreter(args.vocoder_model, args.vocoder_device)), args.vocoder_chunk, prior,
    )
    assembler = FrameAssembler(args.asr_chunk)

    if args.wav:
        audio, rate = soundfile.read(args.wav, dtype="float32")
        name, reference = pathlib.Path(args.wav).stem, args.reference_text
    else:
        row = sorted(load_manifest(args.subset), key=lambda r: r["duration"])[args.index]
        audio, rate = soundfile.read(ROOT / row["audio"], dtype="float32")
        name, reference = pathlib.Path(row["audio"]).stem, row["text"]
    assert rate == SAMPLE_RATE

    block_samples = args.asr_chunk * HOP_SAMPLES
    budget_ms = block_samples / SAMPLE_RATE * 1000
    print(f"{audio.size / SAMPLE_RATE:.1f}s in {budget_ms:.0f}ms blocks, ASR on {', '.join(devices)}, "
          f"vocoder on {args.vocoder_device}, speech stand-in warm in {load_seconds:.1f}s", flush=True)

    spent = []
    for block, late in paced_blocks(audio, block_samples):
        began = time.perf_counter()
        released = began - late
        for mels in assembler.push(block):
            transcriber.push_frames(mels)
        spent.append((time.perf_counter() - began) * 1000)
    heard = transcriber.transcript()
    heard_at = time.perf_counter()
    assert heard, "heard nothing, so there is nothing to say back"
    print(f"heard: {heard}", flush=True)

    spoken = speak(server, name, speakable(heard))
    spoken_at = time.perf_counter()
    synthesised, rate = soundfile.read(spoken["wav"], dtype="float32")
    assert rate == SAMPLE_RATE

    # A chunk of trailing silence, so the last real frames complete a chunk
    # instead of being dropped as a partial one.
    padded = np.concatenate([synthesised, np.zeros(args.vocoder_chunk * HOP_SAMPLES, np.float32)])
    mels = log_mel(padded)
    pieces, first_audio_at = [], None
    for start in range(0, mels.shape[0], args.vocoder_chunk):
        piece = vocoder.push(mels[start : start + args.vocoder_chunk])
        if piece.size and first_audio_at is None:
            first_audio_at = time.perf_counter()
        pieces.append(piece)
    pieces.append(vocoder.flush())
    vocoded_at = time.perf_counter()
    reply = np.concatenate(pieces)[: synthesised.size]
    server.stdin.close()
    server.wait()

    soundfile.write(out / f"{name}_input.wav", audio, SAMPLE_RATE)
    soundfile.write(out / f"{name}_reply.wav", reply, SAMPLE_RATE)

    spent = np.array(spent)
    summary = {
        "input": name,
        "seconds": round(audio.size / SAMPLE_RATE, 1),
        "vocoder": pathlib.Path(args.vocoder_model).name,
        "heard": heard,
        "blocks": int(spent.size),
        "missed_deadline": int((spent > budget_ms).sum()),
        "asr_block_p50_ms": round(float(np.median(spent)), 2),
        "asr_block_p99_ms": round(float(np.percentile(spent, 99)), 2),
        "speech_standin_load_s": load_seconds,
        "speech_standin_ms": round((spoken_at - heard_at) * 1000, 1),
        "first_reply_audio_after_input_ends_ms": round((first_audio_at - released) * 1000, 1),
        "reply_seconds": round(reply.size / SAMPLE_RATE, 2),
        "vocoder_real_time_factor": round((vocoded_at - spoken_at) / (reply.size / SAMPLE_RATE), 3),
        "reply_vs_standin_mel": round(mel_distance(synthesised, reply), 4),
    }
    if reference:
        summary["reference"] = reference
        summary["wer"] = round(word_error_rate([reference], [heard])["wer"], 4)
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
