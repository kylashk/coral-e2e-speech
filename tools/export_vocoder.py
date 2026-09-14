"""Exports the streaming vocoder to INT8 TFLite, ready for the Edge TPU compiler.

The streaming form takes a chunk of normalised log-mel plus one state tensor per
layer that carries history, and returns the next chunk of output plus the
updated states. Every shape is static and the host owns the state, as with the
encoder.

--pqmf chooses where the filterbank runs. With `graph`, the output is 16kHz audio
from a causal synthesis filter inside the model, TAPS // 2 samples late. With
`host`, the output is the four subbands and the host runs synthesis in float.

--clip-percentile bounds every point INT8 has to cover at that percentile of its
absolute value, measured on the calibration audio. The first stage's residual
stream reaches 150 while its 99.9th percentile is about 32, so without clipping
its INT8 step is about one unit against a median of 8.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import soundfile
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech import pqmf
from coral_speech.data import ROOT, load_manifest
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import SAMPLE_RATE, corpus_prior, log_mel
from coral_speech.vocoder import ALL, forward, init_weights, state_frames, zero_states
from export_encoder import convert, random_representative

OUT_DIR = pathlib.Path("build/vocoders")
MODES = ("graph", "host")
BINS = np.logspace(-6, 5, 441)


def load_weights(config, checkpoint: str | None):
    weights = init_weights(config)
    if not checkpoint:
        return weights
    variables = to_variables(weights)
    status = tf.train.Checkpoint(weights=trainable(variables)).restore(checkpoint)
    # expect_partial alone would let a checkpoint that matched nothing through,
    # and random weights would then be measured as if they were trained.
    status.expect_partial().assert_existing_objects_matched()
    print(f"restored {checkpoint}")
    return variables


def utterance_mels(path, prior, chunk_frames: int):
    """Normalised log-mel for a whole file, trimmed to whole chunks, and its audio."""
    audio, rate = soundfile.read(path, dtype="float32")
    assert rate == SAMPLE_RATE, f"{path} is {rate}Hz"
    mean, variance = prior
    mels = (log_mel(audio) - mean) / np.sqrt(variance)
    frames = (mels.shape[0] // chunk_frames) * chunk_frames
    return mels[:frames].reshape(1, 1, frames, -1).astype(np.float32), audio


def streaming_steps(config, weights, mels: np.ndarray, chunk_frames: int, mode: str, tap=None):
    """Runs the float streaming model chunk by chunk, yielding (inputs, output).

    The inputs are exactly what the exported model receives, which makes them the
    calibration data; the outputs are the float reference the INT8 model is
    compared against.
    """
    count = len(state_frames(config))
    states = zero_states(config)
    if mode == "graph":
        states.append(tf.zeros((1, 1, pqmf.HISTORY, config.subbands)))
    for start in range(0, mels.shape[2], chunk_frames):
        chunk = tf.constant(mels[:, :, start : start + chunk_frames])
        inputs = [chunk.numpy(), *[s.numpy() for s in states]]
        subbands, generator_states = forward(config, weights, chunk, states[:count], tap=tap)
        if mode == "graph":
            output, filter_state = pqmf.synthesis_streaming(subbands, states[count])
            states = [*generator_states, filter_state]
        else:
            output, states = subbands, generator_states
        yield inputs, output.numpy()


def build(config, weights, chunk_frames: int, mode: str, tap=None):
    assert not (config.mu and mode == "graph"), (
        "a companded model has to be synthesised on the host, after expansion"
    )
    count = len(state_frames(config))
    signature = [tf.TensorSpec((1, 1, chunk_frames, config.n_mels), tf.float32)]
    signature += [tf.TensorSpec((1, 1, f, c), tf.float32) for f, c in state_frames(config)]
    if mode == "graph":
        signature.append(tf.TensorSpec((1, 1, pqmf.HISTORY, config.subbands), tf.float32))

    @tf.function(input_signature=signature)
    def streaming(mels, *states):
        subbands, new_states = forward(config, weights, mels, list(states[:count]), tap=tap)
        if mode == "host":
            return [subbands, *new_states]
        audio, filter_state = pqmf.synthesis_streaming(subbands, states[count])
        return [audio, *new_states, filter_state]

    return streaming.get_concrete_function(), signature


def calibration(config, weights, subset: str, utterances: int, chunk_frames: int, mode: str, tap=None):
    """Real streaming inputs from training audio, never from the set being evaluated."""
    rows = load_manifest(subset)
    chosen = np.random.default_rng(0).choice(len(rows), utterances, replace=False)
    prior = corpus_prior()

    def generate():
        for index in chosen:
            mels, _ = utterance_mels(ROOT / rows[index]["audio"], prior, chunk_frames)
            for inputs, _ in streaming_steps(config, weights, mels, chunk_frames, mode, tap):
                yield inputs

    return generate


def measure_clip_limits(config, weights, subset, utterances, chunk_frames, percentile) -> dict:
    """The absolute value at `percentile` for every tap point, streaming training audio."""
    histograms = {}

    def record(x, name):
        counts = histograms.setdefault(name, np.zeros(len(BINS) + 1, dtype=np.int64))
        counts += np.bincount(np.searchsorted(BINS, np.abs(x.numpy()).ravel()), minlength=len(BINS) + 1)
        return x

    for _ in calibration(config, weights, subset, utterances, chunk_frames, "host", record)():
        pass
    limits = {}
    for name, counts in histograms.items():
        position = np.searchsorted(np.cumsum(counts), percentile / 100 * counts.sum())
        limits[name] = float(BINS[min(position, len(BINS) - 1)])
    return limits


def clipping_tap(limits: dict):
    def clip(x, name):
        return tf.clip_by_value(x, -limits[name], limits[name])

    return clip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--checkpoint", help="trained weights; random weights are used without it")
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument("--pqmf", choices=MODES, default="graph")
    parser.add_argument(
        "--calibrate",
        help="training subset to calibrate on; without it the model is calibrated "
             "on noise and is valid for timing only",
    )
    parser.add_argument("--calibration-utterances", type=int, default=8)
    parser.add_argument("--clip-percentile", type=float, help="e.g. 99.9; measured on --calibrate audio")
    args = parser.parse_args()

    config = ALL[args.config]
    config.check()
    weights = load_weights(config, args.checkpoint)

    tap, limits, suffix = None, None, ""
    if args.clip_percentile:
        assert args.calibrate, "clip limits are measured on the calibration audio"
        limits = measure_clip_limits(config, weights, args.calibrate, args.calibration_utterances,
                                     args.chunk_frames, args.clip_percentile)
        tap, suffix = clipping_tap(limits), f"_clip{args.clip_percentile:g}"
        widest = sorted(limits.items(), key=lambda item: -item[1])[:5]
        print("widest clip limits: " + ", ".join(f"{name} {value:.1f}" for name, value in widest))

    concrete, signature = build(config, weights, args.chunk_frames, args.pqmf, tap)
    representative = (
        calibration(config, weights, args.calibrate, args.calibration_utterances,
                    args.chunk_frames, args.pqmf, tap)
        if args.calibrate else random_representative(signature)
    )
    model = convert(concrete, signature, representative)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.config}_chunk{args.chunk_frames}_pqmf-{args.pqmf}{suffix}.tflite"
    path.write_bytes(model)
    if limits:
        path.with_suffix(".clip.json").write_text(json.dumps(limits, indent=2) + "\n")
    interpreter = tf.lite.Interpreter(model_content=model)
    ops = sorted({d["op_name"] for d in interpreter._get_ops_details()})
    print(f"{path}  {len(model) / 1024 / 1024:.2f}MiB")
    print(f"  inputs {len(signature)}, ops {', '.join(ops)}")


if __name__ == "__main__":
    main()
