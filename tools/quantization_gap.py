"""Measures how much INT8 quantisation costs, isolated from training quality.

A model overfitted to a handful of utterances transcribes them perfectly in
float. Any error the INT8 model makes on the same audio is quantisation damage
and nothing else, which is not something a WER number on a partly trained model
can separate.

The INT8 model runs through the TFLite reference interpreter rather than the
accelerator. The Edge TPU executes the same INT8 kernels, so this measures the
arithmetic, not the hardware.
"""

import pathlib
import sys

import numpy as np
import sentencepiece as spm
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from coral_speech.data import features_for, load_manifest
from coral_speech.decode import greedy, word_error_rate
from coral_speech.runtime import StreamingSession
from coral_speech.encoder import (
    Block,
    EncoderConfig,
    forward,
    init_weights,
    state_shapes,
    to_variables,
    trainable,
)
from export_encoder import build, calibration_inputs, convert
from train import ctc_loss

TINY = EncoderConfig(
    blocks=(Block(96, 5, stride=2), Block(128, 5, repeats=2), Block(128, 5, stride=2)),
    proj_dim=128,
    vocab=1024,
)
CHUNK = 16
BLANK = TINY.vocab - 1
UTTERANCES = 8


def chunks_of(row) -> np.ndarray:
    from coral_speech.frontend import normalise_features

    features = normalise_features(features_for(row).astype(np.float32))
    frames = (features.shape[0] // CHUNK) * CHUNK
    return features[:frames].reshape(1, 1, frames, TINY.n_mels)


def stream_float(weights, audio) -> np.ndarray:
    states = [tf.zeros((1, *s[1:])) for s in state_shapes(TINY)]
    pieces = []
    for start in range(0, audio.shape[2], CHUNK):
        out, states = forward(TINY, weights, tf.constant(audio[:, :, start : start + CHUNK]), states)
        pieces.append(out.numpy())
    return np.concatenate(pieces, axis=2)[:, 0]


def stream_int8(model: bytes, audio: np.ndarray) -> np.ndarray:
    session = StreamingSession(tf.lite.Interpreter(model_content=model))
    return session.transcribe(audio, CHUNK)


def main() -> None:
    tokenizer = spm.SentencePieceProcessor(model_file="assets/tokenizer/librispeech1023.model")
    rows = sorted(load_manifest("dev-clean"), key=lambda r: r["duration"])[:UTTERANCES]

    from coral_speech.data import batches

    batch = next(batches(rows, tokenizer, batch_size=UTTERANCES, shuffle=False))
    weights = to_variables(init_weights(TINY, seed=3))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(3e-3)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            loss = ctc_loss(TINY, weights, *[tf.constant(b) for b in batch])
        optimiser.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    for i in range(700):
        loss = float(step())
    print(f"overfit loss {loss:.4f}")

    concrete, signature = build(TINY, weights, CHUNK, (0, len(TINY.blocks)))
    model = convert(
        concrete,
        signature,
        lambda: calibration_inputs(TINY, weights, rows, CHUNK, (0, len(TINY.blocks))),
    )
    print(f"int8 model {len(model) / 1024:.0f}KiB")

    references, float_hyps, int8_hyps, deltas = [], [], [], []
    for row in rows:
        audio = chunks_of(row)
        logits_float = stream_float(weights, audio)
        logits_int8 = stream_int8(model, audio)
        deltas.append(float(np.abs(logits_float - logits_int8).mean()))

        references.append(row["text"])
        float_hyps.append(tokenizer.decode(greedy(logits_float, BLANK)[0]))
        int8_hyps.append(tokenizer.decode(greedy(logits_int8, BLANK)[0]))

    float_wer = word_error_rate(references, float_hyps)
    int8_wer = word_error_rate(references, int8_hyps)
    print(f"\nfloat  WER {float_wer['wer']:.4f}  ({float_wer['errors']}/{float_wer['words']})")
    print(f"int8   WER {int8_wer['wer']:.4f}  ({int8_wer['errors']}/{int8_wer['words']})")
    print(f"mean absolute logit difference {np.mean(deltas):.4f}")
    print(f"\nreference: {references[0][:80]}")
    print(f"float    : {float_hyps[0][:80]}")
    print(f"int8     : {int8_hyps[0][:80]}")


if __name__ == "__main__":
    main()
