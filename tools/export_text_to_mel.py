"""Exports the text-to-mel model to INT8 TFLite: an encoder and a streaming decoder.

The encoder takes one-hot phonemes padded to `max_phonemes` and returns their
encodings and log(1 + frames), two outputs of different shapes, once per
sentence. The decoder takes a chunk of regulated frames plus one state tensor
per block and returns the chunk's log-mel plus the updated states, every shape
static and the state owned by the host, as with the vocoder. Regulation and the
lookahead delay run on the host (`coral_speech.speak`).

Calibration uses the training split: real sentences through the float encoder,
regulated with the teacher's durations, streamed through the float decoder.
"""

import argparse
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import load_manifest
from coral_speech.encoder import to_variables, trainable
from coral_speech.regulate import drop_blanks, regulate
from coral_speech.text_to_mel import ALL, decode, encode, init_weights, state_frames, zero_states
from export_encoder import convert, random_representative

OUT_DIR = pathlib.Path("build/text_to_mel")


def load_weights(config, checkpoint: str | None):
    weights = init_weights(config)
    if not checkpoint:
        return weights
    variables = to_variables(weights)
    status = tf.train.Checkpoint(weights=trainable(variables)).restore(checkpoint)
    # expect_partial skips the optimiser; the assert stops a checkpoint that
    # matched nothing from being exported as if it were trained.
    status.expect_partial().assert_existing_objects_matched()
    print(f"restored {checkpoint}")
    return variables


def one_hot(config, phonemes: np.ndarray) -> np.ndarray:
    tokens = np.zeros((1, 1, config.max_phonemes, config.symbols), np.float32)
    tokens[0, 0, np.arange(phonemes.size), phonemes] = 1.0
    return tokens


def build_encoder(config, weights):
    signature = [tf.TensorSpec((1, 1, config.max_phonemes, config.symbols), tf.float32)]

    @tf.function(input_signature=signature)
    def encoder(tokens):
        return list(encode(config, weights, tokens))

    return encoder.get_concrete_function(), signature


def build_decoder(config, weights, chunk_frames: int):
    signature = [tf.TensorSpec((1, 1, chunk_frames, config.channels + 1), tf.float32)]
    signature += [tf.TensorSpec((1, 1, f, config.channels), tf.float32) for f in state_frames(config)]

    @tf.function(input_signature=signature)
    def decoder(frames, *states):
        mels, new_states = decode(config, weights, frames, list(states))
        return [mels, *new_states]

    return decoder.get_concrete_function(), signature


def sentences(subset: str, count: int, config):
    """(phonemes, teacher durations) for the first `count` sentences that fit."""
    rows = load_manifest(subset, max_duration=1e9)
    chosen = []
    for row in rows:
        phonemes, durations = drop_blanks(np.array(row["tokens"]), np.array(row["durations"]))
        if phonemes.size <= config.max_phonemes:
            chosen.append((phonemes, durations))
        if len(chosen) == count:
            return chosen
    return chosen


def calibration(config, weights, subset: str, count: int, chunk_frames: int):
    """Real inputs for each model: one-hots for the encoder, regulated chunks for the decoder."""
    chosen = sentences(subset, count, config)

    def encoder_inputs():
        for phonemes, _ in chosen:
            yield [one_hot(config, phonemes)]

    def decoder_inputs():
        for phonemes, durations in chosen:
            encodings, _ = encode(config, weights, tf.constant(one_hot(config, phonemes)))
            frames = regulate(encodings.numpy()[0, 0, : phonemes.size], durations)
            frames = np.pad(frames, ((0, -frames.shape[0] % chunk_frames), (0, 0)))
            states = zero_states(config)
            for start in range(0, frames.shape[0], chunk_frames):
                chunk = tf.constant(frames[None, None, start : start + chunk_frames])
                yield [chunk.numpy(), *[s.numpy() for s in states]]
                _, states = decode(config, weights, chunk, states)

    return encoder_inputs, decoder_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="default")
    parser.add_argument("--checkpoint", help="trained weights; random weights are used without it")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument(
        "--calibrate",
        help="training subset to calibrate on; without it the models are calibrated on "
             "noise and are valid for timing only",
    )
    parser.add_argument("--calibration-sentences", type=int, default=32)
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)
    encoder, encoder_signature = build_encoder(config, weights)
    decoder, decoder_signature = build_decoder(config, weights, args.chunk_frames)
    if args.calibrate:
        encoder_inputs, decoder_inputs = calibration(
            config, weights, args.calibrate, args.calibration_sentences, args.chunk_frames)
    else:
        encoder_inputs = random_representative(encoder_signature)
        decoder_inputs = random_representative(decoder_signature)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, concrete, signature, inputs in (
        ("encoder", encoder, encoder_signature, encoder_inputs),
        (f"decoder_chunk{args.chunk_frames}", decoder, decoder_signature, decoder_inputs),
    ):
        model = convert(concrete, signature, inputs)
        path = OUT_DIR / f"text_to_mel_{args.config}_{name}.tflite"
        path.write_bytes(model)
        ops = sorted({d["op_name"] for d in tf.lite.Interpreter(model_content=model)._get_ops_details()})
        print(f"{path}  {len(model) / 1024 / 1024:.2f}MiB  ops {', '.join(ops)}")


if __name__ == "__main__":
    main()
