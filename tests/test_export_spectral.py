"""Export tests: the TFLite spectral vocoder must be the TensorFlow spectral vocoder.

The state tensors repeat shapes, so a converter that reordered them would cross
ring buffers without tripping the runtime's shape check, and the audio would
come out wrong instead of failing. Converting without quantisation separates
that from quantisation itself.
"""

import pathlib
import sys

import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.istft import StreamingInverse
from coral_speech.runtime import StreamingSession
from coral_speech.spectral import TINY, forward, init_weights, pack, state_frames
from coral_speech.stream import LiveSpectralVocoder
from export_encoder import convert, random_representative
from export_spectral import build

CHUNK = 8


def test_state_shapes_repeat_so_order_cannot_be_checked_by_shape():
    shapes = state_frames(TINY)
    assert len(set(shapes)) < len(shapes)


def clip_everything(x, name):
    return tf.clip_by_value(x, -0.5, 0.5)


@pytest.mark.parametrize("tap", [None, clip_everything])
def test_the_float_tflite_model_streams_exactly_like_tensorflow(tap):
    weights = init_weights(TINY, seed=4)
    mels = np.random.default_rng(10).standard_normal((1, 1, 32, 64)).astype(np.float32)
    parts, _ = forward(TINY, weights, tf.constant(mels), return_parts=True, tap=tap)
    expected = pack(*parts).numpy()

    concrete, _ = build(TINY, weights, CHUNK, tap)
    model = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()
    actual = StreamingSession(tf.lite.Interpreter(model_content=model)).transcribe(mels, CHUNK)
    np.testing.assert_allclose(actual[:, None], expected, atol=1e-4)


def test_the_int8_model_leaves_exp_to_the_host():
    """ADR 0010: `exp` does not map to the accelerator, so it must not be in the graph."""
    concrete, signature = build(TINY, init_weights(TINY, seed=4), CHUNK)
    model = convert(concrete, signature, random_representative(signature))
    interpreter = tf.lite.Interpreter(model_content=model)

    assert "EXP" not in {d["op_name"] for d in interpreter._get_ops_details()}
    StreamingSession(interpreter)


def test_the_live_vocoder_speaks_what_the_float_model_would():
    """Frames arrive from the frontend in uneven pieces, and the audio must not care."""
    weights = init_weights(TINY, seed=4)
    mels = np.random.default_rng(11).standard_normal((48, 64)).astype(np.float32)
    parts, _ = forward(TINY, weights, tf.constant(mels[None, None]), return_parts=True)
    inverse = StreamingInverse()
    expected = np.concatenate([inverse.push(*(p[0, 0].numpy() for p in parts)), inverse.flush()])

    concrete, _ = build(TINY, weights, CHUNK)
    model = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()
    identity_prior = (np.zeros(64, np.float32), np.ones(64, np.float32))
    vocoder = LiveSpectralVocoder(
        StreamingSession(tf.lite.Interpreter(model_content=model)), CHUNK, identity_prior
    )
    pieces = [vocoder.push(mels[a:b]) for a, b in ((0, 5), (5, 21), (21, 48))]
    actual = np.concatenate([*pieces, vocoder.flush()])
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-7)
