"""Trains the encoder with CTC loss.

The blank symbol is the last output index, so the tokenizer is trained with one
fewer piece than the output width. This keeps the output layer at exactly the
size every budget and compilation figure in results/ was measured against.
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import sentencepiece as spm
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.configs import ALL
from coral_speech.data import batches, load_manifest
from coral_speech.encoder import forward, init_weights, to_variables, trainable


def ctc_loss(config, weights, x, frame_lengths, labels, label_lengths):
    logits, _ = forward(config, weights, x)
    logits = tf.squeeze(logits, axis=1)
    logit_lengths = tf.cast(tf.math.ceil(frame_lengths / config.total_stride()), tf.int32)
    logit_lengths = tf.minimum(logit_lengths, tf.shape(logits)[1])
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="dual_tpu")
    parser.add_argument("--subset", default="dev-clean")
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500)
    args = parser.parse_args()

    config = ALL[args.config]
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    assert tokenizer.get_piece_size() == config.vocab - 1, (
        f"tokenizer has {tokenizer.get_piece_size()} pieces, "
        f"expected {config.vocab - 1} so the last index can be CTC blank"
    )

    rows = load_manifest(args.subset)
    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(args.lr)
    print(f"{len(rows):,} utterances, {sum(int(np.prod(v.shape)) for v in variables) / 1e6:.2f}M params")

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

    seen, start = 0, time.time()
    while seen < args.steps:
        for batch in batches(rows, tokenizer, args.batch_size, seed=seen):
            scale = min(1.0, (seen + 1) / args.warmup)
            optimiser.learning_rate.assign(args.lr * scale)
            loss, norm = step(*batch)
            seen += 1
            if seen % 10 == 0 or seen == 1:
                rate = seen / (time.time() - start)
                print(f"  step {seen:>5}  loss {float(loss):8.3f}  "
                      f"grad {float(norm):7.2f}  {rate:.2f} steps/s")
            if seen >= args.steps:
                break


if __name__ == "__main__":
    main()
