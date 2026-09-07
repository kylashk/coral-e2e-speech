"""Scores a checkpoint and shows what it actually writes.

An aggregate word error rate cannot distinguish a model that is uniformly a
little wrong from one that truncates, loops, or emits nothing. Printing
reference against hypothesis is the only way to tell those apart, and they call
for completely different fixes.
"""

import argparse
import pathlib
import sys

import numpy as np
import sentencepiece as spm
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.configs import ALL
from coral_speech.data import batches, load_manifest, open_stores
from coral_speech.beam import decode_batch
from coral_speech.decode import greedy, word_error_rate
from coral_speech.lm import NgramLM
from coral_speech.encoder import forward, init_weights, to_variables, trainable
from train import logit_lengths_for


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="dual_tpu")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="0 scores the whole subset")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--precomputed", action="store_true")
    parser.add_argument("--beam", type=int, default=0, help="0 decodes greedily")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--lm", help="pickled n-gram model from tools/build_lm.py")
    parser.add_argument("--alpha", type=float, default=0.5, help="language model weight")
    parser.add_argument("--beta", type=float, default=1.0, help="bonus per emitted piece")
    args = parser.parse_args()

    config = ALL[args.config]
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    weights = to_variables(init_weights(config))
    checkpoint = tf.train.Checkpoint(weights=trainable(weights))
    status = checkpoint.restore(args.checkpoint)
    status.expect_partial()
    print(f"restored {args.checkpoint}")

    lm = NgramLM.load(args.lm) if args.lm else None
    if lm:
        print(f"language model: order {lm.order}, {len(lm):,} n-grams, "
              f"alpha={args.alpha} beta={args.beta}")

    rows = sorted(load_manifest(args.subset), key=lambda r: r["duration"])
    if args.limit:
        rows = rows[: args.limit]
    stores = open_stores(args.subset) if args.precomputed else None

    references, hypotheses = [], []
    for x, frame_lengths, labels, label_lengths in batches(
        rows, tokenizer, args.batch_size, shuffle=False, stores=stores
    ):
        logits, _ = forward(config, weights, tf.constant(x))
        logits = tf.squeeze(logits, axis=1).numpy()
        lengths = logit_lengths_for(config, frame_lengths, logits.shape[1]).numpy()
        if args.beam:
            decoded = decode_batch(logits, config.vocab - 1, lengths, beam_width=args.beam,
                                   top_k=args.top_k, lm=lm, alpha=args.alpha, beta=args.beta)
        else:
            decoded = greedy(logits, config.vocab - 1, lengths)
        for ids, label, length in zip(decoded, labels, label_lengths):
            hypotheses.append(tokenizer.decode(ids))
            references.append(tokenizer.decode(label[:length].tolist()))

    result = word_error_rate(references, hypotheses)
    print(f"\n{args.subset}: WER {result['wer']:.4f} "
          f"({result['errors']:,}/{result['words']:,} words, {len(references):,} utterances)")

    ref_words = sum(len(r.split()) for r in references)
    hyp_words = sum(len(h.split()) for h in hypotheses)
    print(f"length ratio hypothesis/reference: {hyp_words / max(ref_words, 1):.3f}")
    empty = sum(1 for h in hypotheses if not h.strip())
    print(f"empty hypotheses: {empty} of {len(hypotheses)}")

    if not args.samples:
        return
    print(f"\n--- {args.samples} samples ---")
    step = max(1, len(references) // args.samples)
    for i in list(range(0, len(references), step))[: args.samples]:
        print(f"\nREF: {references[i]}")
        print(f"HYP: {hypotheses[i]}")


if __name__ == "__main__":
    main()
