"""Exports the streaming encoder to INT8 TFLite, ready for the Edge TPU compiler.

The streaming form takes an audio chunk plus one state tensor per sub-block, and
returns logits plus the updated states. Every shape is static, which is what the
accelerator requires and what lets the host own the ring buffers.
"""

import argparse
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.configs import ALL
from coral_speech.encoder import (
    forward,
    init_weights,
    segment_input_channels,
    state_shapes,
    to_variables,
    trainable,
)

OUT_DIR = pathlib.Path("build/encoders")


def build(config, weights, chunk_frames: int, segment):
    start, _ = segment
    channels = segment_input_channels(config, start)
    frames = chunk_frames // _stride_before(config, start)
    signature = [tf.TensorSpec((1, 1, frames, channels), tf.float32)]
    signature += [tf.TensorSpec(shape, tf.float32) for shape in state_shapes(config, segment)]

    @tf.function(input_signature=signature)
    def streaming(audio, *states):
        out, new_states = forward(config, weights, audio, list(states), segment=segment)
        return [out, *new_states]

    return streaming.get_concrete_function(), signature


def _stride_before(config, start: int) -> int:
    stride = 1
    for block in config.blocks[:start]:
        stride *= block.stride**block.repeats
    return stride


def calibration_inputs(config, weights, rows, chunk_frames, segment):
    """Yields real input tuples by streaming actual audio through the float model.

    Calibrating a streaming model on random noise sets the quantisation range of
    every ring buffer from a distribution the model never produces. Activations
    after ReLU6 are non-negative and bounded, so noise calibration is not a
    conservative approximation, it is simply the wrong range.
    """
    from coral_speech.data import features_for

    total = len(config.blocks)
    cut = segment[0] if segment[0] else segment[1]
    stride = _stride_before(config, segment[0])

    for row in rows:
        features = features_for(row)
        frames = (features.shape[0] // chunk_frames) * chunk_frames
        if frames < chunk_frames:
            continue
        audio = features[:frames].reshape(1, 1, frames, config.n_mels).astype(np.float32)

        front_states = [tf.zeros((1, *s[1:])) for s in state_shapes(config, (0, cut))]
        back_states = [tf.zeros((1, *s[1:])) for s in state_shapes(config, (cut, total))]

        for start in range(0, frames, chunk_frames):
            chunk = tf.constant(audio[:, :, start : start + chunk_frames])
            if segment[0] == 0:
                yield [chunk.numpy(), *[s.numpy() for s in front_states]]
            middle, front_states = forward(config, weights, chunk, front_states, (0, cut))
            if segment[0] != 0:
                yield [middle.numpy(), *[s.numpy() for s in back_states]]
                _, back_states = forward(config, weights, middle, back_states, (cut, total))


def convert(concrete, signature, representative) -> bytes:
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    converter.representative_dataset = representative
    return converter.convert()


def random_representative(signature, samples: int = 16):
    """Noise calibration. Valid for timing work only, never for accuracy."""
    rng = np.random.default_rng(0)
    return lambda: (
        [rng.standard_normal(spec.shape).astype(np.float32) for spec in signature]
        for _ in range(samples)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="single_tpu")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument(
        "--split-after",
        type=int,
        help="block index to cut at, producing two models for two accelerators",
    )
    parser.add_argument(
        "--calibrate",
        help="manifest subset to draw real calibration data from; "
             "without it the model is calibrated on noise and is valid for timing only",
    )
    parser.add_argument("--calibration-utterances", type=int, default=8)
    parser.add_argument("--checkpoint", help="trained weights; random weights are used without it")
    args = parser.parse_args()

    config = ALL[args.config]
    if args.chunk_frames % config.total_stride():
        sys.exit(
            f"chunk of {args.chunk_frames} frames is not divisible by the "
            f"{config.total_stride()}x total stride"
        )

    weights = init_weights(config)
    if args.checkpoint:
        variables = to_variables(weights)
        tf.train.Checkpoint(weights=trainable(variables)).restore(
            args.checkpoint
        ).expect_partial()
        weights = variables
        print(f"restored {args.checkpoint}")
    total = len(config.blocks)
    cut = args.split_after
    segments = [(0, total)] if cut is None else [(0, cut), (cut, total)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.calibrate:
        from coral_speech.data import load_manifest
        rows = sorted(load_manifest(args.calibrate), key=lambda r: r["duration"])
        rows = rows[: args.calibration_utterances]

    for index, segment in enumerate(segments):
        concrete, signature = build(config, weights, args.chunk_frames, segment)
        if rows:
            representative = lambda seg=segment: calibration_inputs(
                config, weights, rows, args.chunk_frames, seg
            )
        else:
            representative = random_representative(signature)
        model = convert(concrete, signature, representative)
        suffix = "" if cut is None else f"_seg{index}"
        path = OUT_DIR / f"{args.config}_chunk{args.chunk_frames}{suffix}.tflite"
        path.write_bytes(model)

        interpreter = tf.lite.Interpreter(model_content=model)
        ops = sorted({d["op_name"] for d in interpreter._get_ops_details()})
        print(f"{path}  {len(model) / 1024 / 1024:.2f}MiB")
        print(f"  inputs {len(signature)}, ops {', '.join(ops)}")


if __name__ == "__main__":
    main()
