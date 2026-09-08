"""Runs the deployed streaming pipeline and scores it.

This is the code path the Pi uses. With --edgetpu it loads the Edge TPU
delegate, one device per segment; without it, the TFLite reference interpreter
runs the same INT8 arithmetic on the host CPU. Comparing the two isolates
quantisation from hardware.
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import sentencepiece as spm

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.beam import prefix_beam_search
from coral_speech.data import load_manifest
from coral_speech.decode import collapse, word_error_rate
from coral_speech.frontend import log_mel, normalise_features
from coral_speech.lm import NgramLM
from coral_speech.runtime import StreamingPipeline, StreamingSession

EDGETPU_LIB = "libedgetpu.so.1"


def make_interpreter(path: str, device: str | None):
    if device:
        from tflite_runtime.interpreter import Interpreter, load_delegate

        return Interpreter(
            model_path=path,
            experimental_delegates=[load_delegate(EDGETPU_LIB, {"device": device})],
        )
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="one per segment, in order")
    parser.add_argument("--edgetpu", action="store_true", help="run on the accelerators")
    parser.add_argument(
        "--device",
        action="append",
        help="accelerator per segment, e.g. usb:0. Defaults to one device per "
             "segment. Pointing two segments at one device works but swaps "
             "weights every call, which M0b measured at roughly eight times the cost.",
    )
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--lm", default="assets/lm/pieces4.pkl")
    parser.add_argument("--no-lm", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--chunk-frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--blank", type=int, default=1023)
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
    print(f"{len(args.model)} segment(s), edgetpu={args.edgetpu}, chunk={args.chunk_frames} frames")

    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    lm = None if args.no_lm else NgramLM.load(args.lm)
    rows = sorted(load_manifest(args.subset), key=lambda r: r["duration"])[: args.limit]

    import soundfile

    references, hypotheses, elapsed, chunks = [], [], 0.0, 0
    for row in rows:
        audio, rate = soundfile.read(f"data/librispeech/{row['audio']}", dtype="float32")
        assert rate == 16000
        features = normalise_features(log_mel(audio)).astype(np.float32)
        usable = (features.shape[0] // args.chunk_frames) * args.chunk_frames
        if usable == 0:
            continue
        batch = features[:usable].reshape(1, 1, usable, features.shape[1])

        start = time.perf_counter()
        logits = pipeline.transcribe(batch, args.chunk_frames)
        elapsed += time.perf_counter() - start
        chunks += usable // args.chunk_frames

        ids = (
            prefix_beam_search(logits[0], args.blank, beam_width=args.beam,
                               lm=lm, alpha=args.alpha, beta=args.beta)
            if args.beam else collapse(logits[0].argmax(-1), args.blank)
        )
        hypotheses.append(tokenizer.decode(ids))
        references.append(row["text"])

    result = word_error_rate(references, hypotheses)
    print(f"\n{args.subset}: WER {result['wer']:.4f} "
          f"({result['errors']:,}/{result['words']:,} words, {len(references)} utterances)")
    print(f"encoder: {elapsed / max(chunks, 1) * 1000:.2f}ms per {args.chunk_frames * 10}ms chunk "
          f"(real-time factor {elapsed / max(chunks, 1) / (args.chunk_frames * 0.01):.3f})")

    for i in range(min(args.samples, len(references))):
        print(f"\nREF: {references[i]}")
        print(f"HYP: {hypotheses[i]}")


if __name__ == "__main__":
    main()
