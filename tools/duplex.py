"""Speech in and speech out at once, on two Corals, against a clock.

A recording is played in 80ms blocks at the speed it was spoken. Every block goes
through one log-mel frontend. Its frames feed the ASR encoder, split across both
accelerators, and the vocoder, which shares the first accelerator with encoder
segment 0 as a co-compiled pair (ADR 0008).

The output speech is the input resynthesised from its log-mel. There is no
text-to-mel model yet, so this measures whether recognition and synthesis can
share the hardware in real time, which is the plumbing such a model plugs into.
"""

import argparse
import json
import pathlib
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
from coral_speech.stream import FrameAssembler, LiveTranscriber, LiveVocoder, paced_blocks
from coral_speech.synthesis import TAPS
from transcribe import make_interpreter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-model", action="append", required=True, help="segment 0, then segment 1")
    parser.add_argument("--asr-device", action="append", help="defaults to usb:0 then usb:1")
    parser.add_argument("--vocoder-model", required=True)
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
    parser.add_argument("--mu", type=int, default=255)
    parser.add_argument("--blank", type=int, default=1023)
    parser.add_argument("--out", default="build/duplex_out")
    parser.add_argument("--results", default="results/m3_duplex.jsonl")
    args = parser.parse_args()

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
    vocoder = LiveVocoder(
        StreamingSession(make_interpreter(args.vocoder_model, args.vocoder_device)),
        args.vocoder_chunk, args.mu, prior,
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
    print(f"{audio.size / SAMPLE_RATE:.1f}s in {budget_ms:.0f}ms blocks: ASR on {', '.join(devices)}, "
          f"vocoder on {args.vocoder_device}", flush=True)

    speech, spent, lateness, spoke = [], [], [], []
    for index, (block, late) in enumerate(paced_blocks(audio, block_samples)):
        began = time.perf_counter()
        produced = 0
        for mels in assembler.push(block):
            transcriber.push_frames(mels)
            out = vocoder.push(mels)
            produced += out.size
            speech.append(out)
        spent.append((time.perf_counter() - began) * 1000)
        lateness.append(late * 1000)
        spoke.append(produced > 0)
        if index % 50 == 0:
            print(f"  {index * budget_ms / 1000:6.1f}s  {transcriber.transcript()[-80:]}", flush=True)

    hypothesis = transcriber.transcript()
    resynthesised = np.concatenate(speech)[TAPS // 2 :]
    original = audio[: resynthesised.size]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    soundfile.write(out / f"{name}_input.wav", original, SAMPLE_RATE)
    soundfile.write(out / f"{name}_resynthesised.wav", resynthesised, SAMPLE_RATE)

    spent, spoke = np.array(spent), np.array(spoke)
    summary = {
        "input": name,
        "seconds": round(audio.size / SAMPLE_RATE, 1),
        "blocks": int(spent.size),
        "missed_deadline": int((spent > budget_ms).sum()),
        "block_p50_ms": round(float(np.median(spent)), 2),
        "block_p99_ms": round(float(np.percentile(spent, 99)), 2),
        "block_max_ms": round(float(spent.max()), 2),
        "block_with_vocoder_p50_ms": round(float(np.median(spent[spoke])), 2),
        "block_without_vocoder_p50_ms": round(float(np.median(spent[~spoke])), 2),
        "lateness_max_ms": round(float(max(lateness)), 2),
        "budget_ms": budget_ms,
        "resynthesis_vs_input_mel": round(float(np.mean(np.abs(log_mel(original) - log_mel(resynthesised)))), 4),
    }
    if reference:
        summary["wer"] = round(word_error_rate([reference], [hypothesis])["wer"], 4)
    print(f"\nREF: {reference}\nHYP: {hypothesis}\n")
    print(json.dumps(summary, indent=2))
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
