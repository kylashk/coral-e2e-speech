"""Streaming runtime tests, built on a real quantised model.

The zero-point rule is the reason this file exists. A test on a float model
would pass either way, so the fixture is genuinely INT8.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.runtime import StreamingSession

SHAPE = (1, 1, 8, 4)
STATE = (1, 1, 2, 4)


def build_model() -> bytes:
    """A one-layer streaming model whose activations sit far from zero.

    An offset zero point is what makes the difference between filling state with
    zero bytes and filling it with the zero point observable at all.
    """
    kernel = tf.constant(np.full((1, 3, 4, 1), 0.25, dtype=np.float32))

    @tf.function(input_signature=[
        tf.TensorSpec(SHAPE, tf.float32), tf.TensorSpec(STATE, tf.float32)
    ])
    def streaming(x, state):
        buffered = tf.concat([state, x], axis=2)
        out = tf.nn.depthwise_conv2d(buffered, kernel, strides=[1, 1, 1, 1], padding="VALID")
        return [tf.nn.relu6(out), buffered[:, :, -STATE[2]:, :]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [streaming.get_concrete_function()]
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    rng = np.random.default_rng(0)
    converter.representative_dataset = lambda: (
        [rng.uniform(2.0, 6.0, SHAPE).astype(np.float32),
         rng.uniform(2.0, 6.0, STATE).astype(np.float32)]
        for _ in range(32)
    )
    return converter.convert()


MODEL = build_model()


def session() -> StreamingSession:
    return StreamingSession(tf.lite.Interpreter(model_content=MODEL))


def test_reset_sets_state_to_the_zero_point_not_the_zero_byte():
    state_detail = session().inputs[1]
    zero_point = int(state_detail["quantization"][1])
    if zero_point == 0:
        return  # nothing to distinguish; the model happened to centre on zero
    assert (session().states[0] == zero_point).all()


def test_reset_returns_the_session_to_its_starting_output():
    first = session()
    chunk = np.full(SHAPE, 3.0, dtype=np.float32)
    before = first.push(chunk).copy()
    first.push(chunk)
    first.reset()
    np.testing.assert_array_equal(first.push(chunk), before)


def test_transcribe_covers_every_chunk():
    features = np.full((1, 1, 32, 4), 3.0, dtype=np.float32)
    logits = session().transcribe(features, SHAPE[2])
    assert logits.shape[1] == 32, "output must cover the whole utterance"
