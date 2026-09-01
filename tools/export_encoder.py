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
from coral_speech.encoder import forward, init_weights, state_shapes

OUT_DIR = pathlib.Path("build/encoders")


def build(config, weights, chunk_frames: int):
    shapes = state_shapes(config)
    signature = [tf.TensorSpec((1, 1, chunk_frames, config.n_mels), tf.float32)]
    signature += [tf.TensorSpec(shape, tf.float32) for shape in shapes]

    @tf.function(input_signature=signature)
    def streaming(audio, *states):
        logits, new_states = forward(config, weights, audio, list(states))
        return [logits, *new_states]

    return streaming.get_concrete_function(), signature


def convert(concrete, signature) -> bytes:
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    rng = np.random.default_rng(0)
    converter.representative_dataset = lambda: (
        [rng.standard_normal(spec.shape).astype(np.float32) for spec in signature]
        for _ in range(16)
    )
    return converter.convert()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="single_tpu")
    parser.add_argument("--chunk-frames", type=int, default=16)
    args = parser.parse_args()

    config = ALL[args.config]
    if args.chunk_frames % config.total_stride():
        sys.exit(
            f"chunk of {args.chunk_frames} frames is not divisible by the "
            f"{config.total_stride()}x total stride"
        )

    weights = init_weights(config)
    concrete, signature = build(config, weights, args.chunk_frames)
    model = convert(concrete, signature)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.config}_chunk{args.chunk_frames}.tflite"
    path.write_bytes(model)

    interpreter = tf.lite.Interpreter(model_content=model)
    ops = sorted({d["op_name"] for d in interpreter._get_ops_details()})
    print(f"{path}  {len(model) / 1024 / 1024:.2f}MiB")
    print(f"  inputs {len(signature)}, ops {', '.join(ops)}")


if __name__ == "__main__":
    main()
