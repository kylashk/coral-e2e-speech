"""Simulated INT8 must round where the converter rounds, and over the same ranges.

Quantisation-aware training only helps if the rounding it trains against is the
rounding the exported model does. Two places can drift: the range each
activation is quantised over, which the converter picks, and the weights, which
it rounds per output channel.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.quantize import fake_quant_tap, quantised_weights
from coral_speech.spectral import TINY, forward, init_weights
from export_encoder import convert
from export_spectral import build

CHUNK = 8


def tap_limits(weights, mels) -> dict:
    """Half of every tap's largest value, so each limit truly clips."""
    peaks = {}

    def record(x, name):
        peaks[name] = float(tf.reduce_max(tf.abs(x)))
        return x

    forward(TINY, weights, tf.constant(mels), tap=record)
    return {name: peak / 2 for name, peak in peaks.items()}


def test_every_tap_is_quantised_over_exactly_its_limit():
    """clip_by_value alone left each pointwise output on its unclipped range, up to 4.2x coarser."""
    weights = init_weights(TINY, seed=4)
    mels = np.random.default_rng(10).standard_normal((1, 1, 64, 64)).astype(np.float32)
    limits = tap_limits(weights, mels)
    concrete, signature = build(TINY, weights, CHUNK, fake_quant_tap(limits))
    representative = lambda: (
        [mels[:, :, start : start + CHUNK], *[np.zeros(spec.shape, np.float32) for spec in signature[1:]]]
        for start in range(0, mels.shape[2], CHUNK)
    )
    model = convert(concrete, signature, representative)

    interpreter = tf.lite.Interpreter(
        model_content=model,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    details = {d["index"]: d for d in interpreter.get_tensor_details()}
    spans, expected = [], []
    # The residual stream's convolutions and sums, in the order forward() taps them.
    outputs = [details[op["outputs"][0]] for op in interpreter._get_ops_details()
               if op["op_name"] in ("CONV_2D", "ADD") and details[op["outputs"][0]]["shape"][-1] == TINY.channels]
    for output, limit in zip(outputs, limits.values(), strict=True):
        spans.append(255 * output["quantization"][0])
        # A tap whose only reader is a ReLU gets the ReLU fused in, over [0, limit].
        expected.append(limit if "Relu" in output["name"] else 2 * limit)
    np.testing.assert_allclose(spans, expected, rtol=0.01)


def test_weights_round_per_output_channel_and_biases_do_not():
    weights = init_weights(TINY, seed=4)
    rounded = quantised_weights(weights)
    for kernel, original in ((rounded["prologue"], weights["prologue"]),
                             (rounded["blocks"][1]["pointwise"], weights["blocks"][1]["pointwise"])):
        kernel = kernel.numpy()
        for channel in range(kernel.shape[-1]):
            values = kernel[..., channel]
            assert len(np.unique(values)) <= 255
            np.testing.assert_allclose(np.abs(values).max(), np.abs(original[..., channel]).max(), rtol=1e-5)
    np.testing.assert_array_equal(rounded["blocks"][0]["dilated_bias"], weights["blocks"][0]["dilated_bias"])


def test_rounding_passes_gradients_straight_through():
    weights = {"blocks": [], "prologue": tf.Variable(init_weights(TINY, seed=4)["prologue"])}
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(quantised_weights(weights)["prologue"] ** 2)
    gradient = tape.gradient(loss, weights["prologue"]).numpy()
    assert (gradient != 0).mean() > 0.99
