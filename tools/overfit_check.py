"""Overfits a handful of utterances to prove the training loop can learn.

A CTC loop with a misaligned length, a wrong blank index or a detached gradient
still produces a plausible loss curve on real data. It cannot drive the loss on
eight fixed utterances to near zero. That is the check worth having before
spending money on a GPU.
"""

import pathlib
import sys

import numpy as np
import sentencepiece as spm
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.configs import ALL
from coral_speech.data import batches, load_manifest
from coral_speech.encoder import Block, EncoderConfig, forward, init_weights, to_variables, trainable

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from train import ctc_loss

# Small enough to overfit quickly, same shape family as the real encoder.
TINY = EncoderConfig(
    blocks=(Block(96, 5, stride=2), Block(128, 5, repeats=2), Block(128, 5, stride=2)),
    proj_dim=128,
    vocab=1024,
)


def main() -> None:
    tokenizer = spm.SentencePieceProcessor(
        model_file="assets/tokenizer/librispeech1023.model"
    )
    rows = sorted(load_manifest("dev-clean"), key=lambda r: r["duration"])[:8]
    batch = next(batches(rows, tokenizer, batch_size=8, shuffle=False))

    weights = to_variables(init_weights(TINY, seed=3))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(3e-3)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            loss = ctc_loss(TINY, weights, *[tf.constant(b) for b in batch])
        grads = tape.gradient(loss, variables)
        optimiser.apply_gradients(zip(grads, variables))
        return loss

    first = float(step())
    for i in range(400):
        loss = float(step())
        if (i + 1) % 100 == 0:
            print(f"  step {i + 1:>4}  loss {loss:8.3f}")

    print(f"\nfirst {first:.2f} -> final {loss:.2f}")
    if loss > 0.05 * first:
        sys.exit(f"FAILED: loss only fell to {loss / first:.1%} of its start")
    print("PASS: the loop can drive CTC loss to near zero on fixed data")


if __name__ == "__main__":
    main()
