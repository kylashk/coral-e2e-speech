"""Simulated INT8, for training against the rounding the exported model does and for exporting it.

Activations: the export clipped each residual-stream tap with clip_by_value,
and the converter carried that range into the prologue, the dilated
convolutions and the sums, but not into the pointwise convolutions. It
quantised those over their unclipped calibration range, up to 4.2 times
coarser than the clip (`results/m3_spectral_qat.md`). A FakeQuant op both
clamps and fixes the range the converter uses, so the exported model and a
model trained through the same tap round identically.

Weights: the converter rounds each convolution kernel per output channel,
symmetrically, over its largest magnitude. Biases stay 32-bit.
"""

import tensorflow as tf


def fake_quant_tap(limits: dict):
    """A `spectral.forward` tap that quantises each point to 8 bits over [-limit, limit]."""

    def quantise(x, name):
        return tf.quantization.fake_quant_with_min_max_vars(x, -limits[name], limits[name], num_bits=8)

    return quantise


def quantised_weights(weights):
    """The weights as the converter will round them. Gradients pass straight through the rounding."""
    if isinstance(weights, dict):
        return {key: quantised_weights(value) for key, value in weights.items()}
    if isinstance(weights, list):
        return [quantised_weights(value) for value in weights]
    if len(weights.shape) != 4:
        return weights
    # The range follows the weights rather than being learned, as the converter
    # measures it, so no gradient flows into it.
    limit = tf.stop_gradient(tf.reduce_max(tf.abs(weights), axis=[0, 1, 2]))
    return tf.quantization.fake_quant_with_min_max_vars_per_channel(
        weights, -limit, limit, num_bits=8, narrow_range=True)
