"""Transcribes audio arriving in real time, and reports whether it kept up.

The measurement here is not word error rate, which `transcribe.py` already
covers. It is whether the whole pipeline finishes a block of audio before the
next one arrives. `transcribe.py` timed only the encoder and fed it as fast as
it would go, so a decoder or a filterbank slow enough to break live use would
not have shown up in any number recorded so far.
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import sentencepiece as spm
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import load_manifest
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, corpus_prior
from coral_speech.lm import NgramLM
from coral_speech.runtime import StreamingPipeline, StreamingSession
from coral_speech.stream import LiveTranscriber, paced_blocks
from transcribe import make_interpreter


def source_audio(args) -> tuple[np.ndarray, str]:
    """Returns the waveform to play and the reference text, if one is known."""
    if args.wav:
        audio, rate = soundfile.read(args.wav, dtype="float32")
        assert rate == SAMPLE_RATE, f"{args.wav} is {rate}Hz, expected {SAMPLE_RATE}"
        return audio, ""

    rows = sorted(load_manifest(args.subset), key=lambda r: r["duration"])
    row = rows[args.index]
    audio, rate = soundfile.read(f"data/librispeech/{row['audio']}", dtype="float32")
    assert rate == SAMPLE_RATE
    return audio, row["text"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="one per segment, in order")
    parser.add_argument("--edgetpu", action="store_true")
    parser.add_argument("--device", action="append", help="accelerator per segment, e.g. usb:0")
    parser.add_argument("--wav", help="16kHz mono file to play at its own speed")
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--index", type=int, default=1500, help="utterance in the sorted subset")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--lm", default="assets/lm/pieces4.pkl")
    parser.add_argument("--no-lm", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--beam", type=int, default=16, help="0 decodes greedily")
    parser.add_argument("--chunk-frames", type=int, default=8)
    parser.add_argument("--blank", type=int, default=1023)
    parser.add_argument("--norm-prior", help="corpus statistics from tools/measure_norm_stats.py")
    args = parser.parse_args()

    if not args.edgetpu:
        devices = [None] * len(args.model)
    elif args.device:
        assert len(args.device) == len(args.model), "give one --device per --model"
        devices = args.device
    else:
        devices = [f"usb:{i}" for i in range(len(args.model))]

    pipeline = StreamingPipeline(
        [StreamingSession(make_interpreter(m, d)) for m, d in zip(args.model, devices)]
    )
    live = LiveTranscriber(
        pipeline,
        spm.SentencePieceProcessor(model_file=args.tokenizer),
        args.chunk_frames,
        args.blank,
        lm=None if args.no_lm or not args.beam else NgramLM.load(args.lm),
        beam_width=args.beam,
        alpha=args.alpha,
        beta=args.beta,
        prior=corpus_prior(args.norm_prior) if args.norm_prior else None,
    )

    audio, reference = source_audio(args)
    block_samples = args.chunk_frames * HOP_SAMPLES
    block_ms = block_samples / SAMPLE_RATE * 1000
    print(f"{audio.size / SAMPLE_RATE:.1f}s of audio in {block_ms:.0f}ms blocks, "
          f"edgetpu={args.edgetpu}, beam={args.beam}")
    if reference:
        print(f"REF: {reference}")

    interactive = sys.stdout.isatty()
    spent, lateness, shown = [], [], ""
    for index, (block, late) in enumerate(paced_blocks(audio, block_samples)):
        start = time.perf_counter()
        transcript = live.push(block)
        spent.append((time.perf_counter() - start) * 1000)
        lateness.append(late * 1000)

        if transcript != shown:
            shown = transcript
            if interactive:
                print(f"\r{transcript[-110:]}", end="", flush=True)
            elif index % 25 == 0:
                print(f"  {index * block_ms / 1000:5.1f}s  {transcript[-90:]}", flush=True)

    print(f"\rHYP: {shown}\n")
    spent = np.array(spent)
    missed = int((spent > block_ms).sum())
    print(f"blocks: {len(spent)}, missed deadline: {missed} ({missed / len(spent):.1%})")
    print(f"per block: median {np.median(spent):.1f}ms, p95 {np.percentile(spent, 95):.1f}ms, "
          f"max {spent.max():.1f}ms, budget {block_ms:.0f}ms")
    print(f"lateness: median {np.median(lateness):.1f}ms, max {max(lateness):.1f}ms")


if __name__ == "__main__":
    main()
