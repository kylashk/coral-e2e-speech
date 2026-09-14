"""Export tests: the TFLite streaming vocoder must be the TensorFlow streaming vocoder.

Several of the vocoder's state tensors share a shape, so a converter that
reordered inputs or outputs would cross ring buffers without tripping the
runtime's shape check, and the audio would come out wrong instead of failing.
Converting without quantisation separates that from quantisation itself.
"""

import pathlib
import sys

import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.runtime import StreamingSession
from coral_speech.vocoder import VocoderConfig, init_weights, state_frames
from export_vocoder import build, streaming_steps

CONFIG = VocoderConfig(base_channels=32)
CHUNK = 8


def test_a_companded_model_cannot_use_the_in_graph_filterbank():
    """Synthesis has to follow expansion, and expansion runs on the host."""
    companded = VocoderConfig(base_channels=32, mu=255)
    with pytest.raises(AssertionError, match="host"):
        build(companded, init_weights(companded), CHUNK, "graph")


def test_state_shapes_repeat_so_order_cannot_be_checked_by_shape():
    shapes = state_frames(CONFIG)
    assert len(set(shapes)) < len(shapes)


def clip_everything(x, name):
    return tf.clip_by_value(x, -0.5, 0.5)


@pytest.mark.parametrize("mode", ["graph", "host"])
@pytest.mark.parametrize("tap", [None, clip_everything])
def test_float_tflite_streams_exactly_like_tensorflow(mode, tap):
    weights = init_weights(CONFIG, seed=4)
    mels = np.random.default_rng(10).standard_normal((1, 1, 32, 64)).astype(np.float32)
    expected = np.concatenate(
        [out for _, out in streaming_steps(CONFIG, weights, mels, CHUNK, mode, tap)], axis=2
    )

    concrete, _ = build(CONFIG, weights, CHUNK, mode, tap)
    model = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()
    actual = StreamingSession(tf.lite.Interpreter(model_content=model)).transcribe(mels, CHUNK)
    np.testing.assert_allclose(actual[:, None], expected, atol=1e-4)
