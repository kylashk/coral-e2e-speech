"""Exports the spectral vocoder to streaming INT8 TFLite, ready for the Edge TPU compiler.

A chunk of normalised log-mel and one state tensor per block go in. One packed
spectrum and the updated states come out, every shape static and the state
owned by the host, as with the encoder. `exp` and the inverse transform do not
map to the accelerator (ADR 0010), so they run on the host in
`coral_speech.istft`, which also inverts the packing.

--clip-percentile bounds every residual-stream tap at that percentile of its
absolute value on the calibration audio. The last block's sum reaches 262
while its 99.9th percentile is 59 and its median 2, so unclipped its INT8 step
is 1.67. --clip-limits reuses limits instead, such as the ones a
quantisation-aware run trained against. Either way each tap is a FakeQuant op
(`coral_speech.quantize`), because the converter did not carry a plain clip's
range into the pointwise convolutions.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import corpus_prior
from coral_speech.spectral import ALL, forward, init_weights, pack, state_frames, zero_states
from export_encoder import convert, random_representative
from coral_speech.quantize import fake_quant_tap
from export_vocoder import OUT_DIR, clip_limits, utterance_mels


def load_weights(config, checkpoint: str | None):
    weights = init_weights(config)
    if not checkpoint:
        return weights
    variables = to_variables(weights)
    status = tf.train.Checkpoint(weights=trainable(variables)).restore(checkpoint)
    # expect_partial skips the discriminator and optimisers; the assert stops a
    # checkpoint that matched nothing from being measured as if it were trained.
    status.expect_partial().assert_existing_objects_matched()
    print(f"restored {checkpoint}")
    return variables


def build(config, weights, chunk_frames: int, tap=None):
    signature = [tf.TensorSpec((1, 1, chunk_frames, config.n_mels), tf.float32)]
    signature += [tf.TensorSpec((1, 1, f, config.channels), tf.float32) for f in state_frames(config)]

    @tf.function(input_signature=signature)
    def streaming(mels, *states):
        parts, new_states = forward(config, weights, mels, list(states), return_parts=True, tap=tap)
        return [pack(*parts), *new_states]

    return streaming.get_concrete_function(), signature


def calibration(config, weights, directory: str, utterances: int, chunk_frames: int, tap=None):
    """Real streaming inputs, from audio drawn like the training set and never the evaluation set."""
    paths = sorted(pathlib.Path(directory).glob("*.wav"))[:utterances]
    assert paths, f"no wavs in {directory}"
    prior = corpus_prior()

    def generate():
        for path in paths:
            mels, _ = utterance_mels(path, prior, chunk_frames)
            states = zero_states(config)
            for start in range(0, mels.shape[2], chunk_frames):
                chunk = tf.constant(mels[:, :, start : start + chunk_frames])
                yield [chunk.numpy(), *[s.numpy() for s in states]]
                _, states = forward(config, weights, chunk, states, return_parts=True, tap=tap)

    return generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", help="trained weights; random weights are used without it")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument(
        "--calibrate",
        help="directory of 16kHz wavs from the training distribution; without it the "
             "model is calibrated on noise and is valid for timing only",
    )
    parser.add_argument("--calibration-utterances", type=int, default=16)
    clipping = parser.add_mutually_exclusive_group()
    clipping.add_argument("--clip-percentile", type=float, help="e.g. 99.9; measured on --calibrate audio")
    clipping.add_argument("--clip-limits", help="a .clip.json to reuse, e.g. the one training quantised against")
    parser.add_argument("--name", help="output file name without extension, for one of several checkpoints")
    args = parser.parse_args()

    config = ALL[args.config]
    weights = load_weights(config, args.checkpoint)

    tap, limits, suffix = None, None, ""
    if args.clip_limits:
        assert args.name, "name the export: reused limits say nothing about which checkpoint this is"
        limits = json.loads(pathlib.Path(args.clip_limits).read_text())
        tap = fake_quant_tap(limits)
    if args.clip_percentile:
        assert args.calibrate, "clip limits are measured on the calibration audio"

        def run(record):
            for _ in calibration(config, weights, args.calibrate, args.calibration_utterances,
                                 args.chunk_frames, record)():
                pass

        limits = clip_limits(run, args.clip_percentile)
        tap, suffix = fake_quant_tap(limits), f"_clip{args.clip_percentile:g}"
        widest = sorted(limits.items(), key=lambda item: -item[1])[:5]
        print("widest clip limits: " + ", ".join(f"{name} {value:.1f}" for name, value in widest))

    concrete, signature = build(config, weights, args.chunk_frames, tap)
    representative = (
        calibration(config, weights, args.calibrate, args.calibration_utterances, args.chunk_frames, tap)
        if args.calibrate else random_representative(signature)
    )
    model = convert(concrete, signature, representative)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.name or f'spectral_{args.config}_chunk{args.chunk_frames}{suffix}'}.tflite"
    path.write_bytes(model)
    if limits:
        path.with_suffix(".clip.json").write_text(json.dumps(limits, indent=2) + "\n")
    interpreter = tf.lite.Interpreter(model_content=model)
    ops = sorted({d["op_name"] for d in interpreter._get_ops_details()})
    print(f"{path}  {len(model) / 1024 / 1024:.2f}MiB")
    print(f"  inputs {len(signature)}, ops {', '.join(ops)}")


if __name__ == "__main__":
    main()
