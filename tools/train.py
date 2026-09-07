"""Trains the encoder with CTC loss.

The blank symbol is the last output index, so the tokenizer is trained with one
fewer piece than the output width. This keeps the output layer at exactly the
size every budget and compilation figure in results/ was measured against.

Checkpoints save every --save-every steps and --resume continues from the last
one, because rented spot GPUs are interrupted without warning.
"""

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import sentencepiece as spm
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.augment import spec_augment
from coral_speech.configs import ALL
from coral_speech.data import batches, load_manifest, open_stores
from coral_speech.decode import greedy, word_error_rate
from coral_speech.encoder import forward, init_weights, to_variables, trainable


def ctc_loss(config, weights, x, frame_lengths, labels, label_lengths):
    logits, _ = forward(config, weights, x)
    logits = tf.squeeze(logits, axis=1)
    logit_lengths = logit_lengths_for(config, frame_lengths, tf.shape(logits)[1])
    return tf.reduce_mean(
        tf.nn.ctc_loss(
            labels=labels,
            logits=logits,
            label_length=label_lengths,
            logit_length=logit_lengths,
            logits_time_major=False,
            blank_index=config.vocab - 1,
        )
    )


def learning_rate(step: int, peak: float, warmup: int, total: int, final_fraction: float) -> float:
    """Linear warmup, then cosine decay to a small fraction of the peak.

    The previous schedule warmed up and then held the rate constant for the whole
    run. Decaying it is worth more to final word error rate than any optimiser
    choice, because CTC keeps making large alignment corrections at a high rate
    and never settles.
    """
    if step < warmup:
        return peak * step / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (final_fraction + (1.0 - final_fraction) * cosine)


def logit_lengths_for(config, frame_lengths, cap):
    lengths = tf.cast(tf.math.ceil(frame_lengths / config.total_stride()), tf.int32)
    return tf.minimum(lengths, cap)


def evaluate(config, weights, rows, tokenizer, batch_size: int, limit: int, stores=None) -> dict:
    """Greedy WER over a fixed slice of a manifest."""
    references, hypotheses = [], []
    for batch in batches(rows[:limit], tokenizer, batch_size, shuffle=False, stores=stores):
        x, frame_lengths, labels, label_lengths = batch
        logits, _ = forward(config, weights, tf.constant(x))
        logits = tf.squeeze(logits, axis=1).numpy()
        lengths = logit_lengths_for(config, frame_lengths, logits.shape[1]).numpy()
        for ids, label, length in zip(greedy(logits, config.vocab - 1, lengths), labels, label_lengths):
            hypotheses.append(tokenizer.decode(ids))
            references.append(tokenizer.decode(label[:length].tolist()))
    return word_error_rate(references, hypotheses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="dual_tpu")
    parser.add_argument("--subset", default="train-clean-100",
                        help="one subset, or several comma-separated")
    parser.add_argument("--dev-subset", default="dev-clean")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--lr", type=float, default=8e-4, help="peak learning rate")
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--final-lr-fraction", type=float, default=0.01)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--out", default="build/train")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-utterances", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--patience",
        type=int,
        default=6,
        help="stop after this many evaluations with no improvement; 0 disables",
    )
    parser.add_argument(
        "--precomputed",
        action="store_true",
        help="read features from the store built by tools/precompute_features.py",
    )
    args = parser.parse_args()

    config = ALL[args.config]
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    assert tokenizer.get_piece_size() == config.vocab - 1, (
        f"tokenizer has {tokenizer.get_piece_size()} pieces, "
        f"expected {config.vocab - 1} so the last index can be CTC blank"
    )

    rows = load_manifest(args.subset)
    dev_rows = sorted(load_manifest(args.dev_subset), key=lambda r: r["duration"])
    stores = open_stores(args.subset) if args.precomputed else None
    dev_stores = open_stores(args.dev_subset) if args.precomputed else None
    weights = to_variables(init_weights(config))

    # Checkpoint order follows trainable(), which walks the weight tree in
    # insertion order. Changing the tree's shape invalidates old checkpoints.
    variables = trainable(weights)
    # AdamW rather than Adam: the only difference is decoupled weight decay, and
    # this run previously had no regularisation but SpecAugment. A 8.8M model on
    # 100 hours of read speech has room to memorise.
    optimiser = tf.keras.optimizers.AdamW(
        learning_rate=args.lr, weight_decay=args.weight_decay
    )
    step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)
    checkpoint = tf.train.Checkpoint(
        weights=variables, optimiser=optimiser, step=step_counter
    )
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(checkpoint, str(out / "ckpt"), max_to_keep=3)
    # The rolling checkpoints are the most recent three, which is not the same
    # as the best. The previous run's best score came at step 75,000 and had
    # been rotated away by the time the run finished.
    best_manager = tf.train.CheckpointManager(checkpoint, str(out / "best"), max_to_keep=1)

    if args.resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"resumed from {manager.latest_checkpoint} at step {int(step_counter)}")

    params = sum(int(np.prod(v.shape)) for v in variables)
    print(f"{len(rows):,} utterances, {params / 1e6:.2f}M params, augment={args.augment}")

    signature = [
        tf.TensorSpec([None, 1, None, config.n_mels], tf.float32),
        tf.TensorSpec([None], tf.int32),
        tf.TensorSpec([None, None], tf.int32),
        tf.TensorSpec([None], tf.int32),
    ]

    @tf.function(input_signature=signature)
    def step(x, frame_lengths, labels, label_lengths):
        with tf.GradientTape() as tape:
            loss = ctc_loss(config, weights, x, frame_lengths, labels, label_lengths)
        grads = tape.gradient(loss, variables)
        grads, norm = tf.clip_by_global_norm(grads, 5.0)
        optimiser.apply_gradients(zip(grads, variables))
        return loss, norm

    log = (out / "log.jsonl").open("a")
    rng = np.random.default_rng(0)
    start, window = time.time(), []
    best_wer, best_step, since_best = float("inf"), 0, 0

    while int(step_counter) < args.steps:
        epoch_seed = int(step_counter)
        for x, frame_lengths, labels, label_lengths in batches(
            rows, tokenizer, args.batch_size, seed=epoch_seed, stores=stores
        ):
            if args.augment:
                x = spec_augment(x, frame_lengths, rng)

            current = int(step_counter) + 1
            optimiser.learning_rate.assign(
                learning_rate(current, args.lr, args.warmup, args.steps, args.final_lr_fraction)
            )
            loss, norm = step(x, frame_lengths, labels, label_lengths)
            step_counter.assign(current)
            window.append(float(loss))

            if current % 50 == 0:
                rate = current / max(time.time() - start, 1e-9)
                record = {"step": current, "loss": round(float(np.mean(window)), 4),
                          "grad_norm": round(float(norm), 3), "steps_per_s": round(rate, 3)}
                print(f"  step {current:>7}  loss {record['loss']:8.3f}  "
                      f"grad {record['grad_norm']:7.2f}  {rate:.2f} steps/s")
                log.write(json.dumps(record) + "\n")
                log.flush()
                window = []

            if current % args.save_every == 0:
                manager.save()

            if current % args.eval_every == 0:
                result = evaluate(config, weights, dev_rows, tokenizer,
                                  args.batch_size, args.eval_utterances, stores=dev_stores)
                improved = result["wer"] < best_wer - 1e-6
                if improved:
                    best_wer, best_step, since_best = result["wer"], current, 0
                    best_manager.save()
                else:
                    since_best += 1
                print(f"  eval  step {current}  WER {result['wer']:.4f} "
                      f"({result['errors']}/{result['words']})"
                      f"{'  best' if improved else f'  no gain for {since_best}'}")
                log.write(json.dumps({"step": current, "best_wer": best_wer, **result}) + "\n")
                log.flush()

                if args.patience and since_best >= args.patience:
                    print(f"early stop: {since_best} evaluations without improvement on "
                          f"{best_wer:.4f} at step {best_step}")
                    manager.save()
                    return

            if int(step_counter) >= args.steps:
                break

    manager.save()
    print(f"done at step {int(step_counter)}, checkpoints in {out / 'ckpt'}, "
          f"best WER {best_wer:.4f} at step {best_step} in {out / 'best'}")


if __name__ == "__main__":
    main()
