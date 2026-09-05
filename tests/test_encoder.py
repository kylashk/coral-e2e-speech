"""The streaming encoder must produce exactly what the batch encoder produces.

This is the property the whole streaming design rests on. The Edge TPU has no
variable operations, so recurrent state lives outside the graph in host-owned
ring buffers. If the buffers are misaligned by even one frame the model still
runs and still produces plausible output, so only a numerical comparison against
the batch form catches it.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.encoder import (
    Block,
    EncoderConfig,
    forward,
    init_weights,
    parameter_count,
    state_shapes,
)

# The widening block is deliberate. A residual whose input and output widths
# differ is the case that broke the first export, and a config where every
# stride-1 block keeps its width never exercises the projection.
CONFIG = EncoderConfig(
    blocks=(
        Block(32, 5, stride=2),
        Block(40, 5, dilation=2, repeats=2),
        Block(48, 3, stride=2),
        Block(56, 3, repeats=2),
    ),
    n_mels=16,
    proj_dim=32,
    vocab=64,
)


def test_total_stride_multiplies_across_repeats():
    assert CONFIG.total_stride() == 4


def test_residual_projection_spans_a_width_change():
    widening = EncoderConfig(blocks=(Block(24, 3, repeats=2),), n_mels=8, proj_dim=8, vocab=8)
    weights = init_weights(widening)
    assert weights["blocks"][0]["residual"].shape == (1, 1, 8, 24)
    out, _ = forward(widening, weights, tf.zeros((1, 1, 16, 8)))
    assert out.shape == (1, 1, 16, 8)


def test_receptive_field_grows_with_dilation():
    wide = EncoderConfig(blocks=(Block(8, 5, dilation=4),), n_mels=4)
    narrow = EncoderConfig(blocks=(Block(8, 5, dilation=1),), n_mels=4)
    assert wide.receptive_field() > narrow.receptive_field()


def test_one_state_per_sub_block():
    assert len(state_shapes(CONFIG)) == sum(b.repeats for b in CONFIG.blocks)


def test_parameter_count_totals_its_parts():
    counts = parameter_count(CONFIG)
    assert counts["total"] == sum(v for k, v in counts.items() if k != "total")


def test_streaming_matches_batch():
    weights = init_weights(CONFIG, seed=7)
    frames, chunk = 256, 32
    audio = np.random.default_rng(1).standard_normal((1, 1, frames, CONFIG.n_mels)).astype("float32")

    batch, _ = forward(CONFIG, weights, tf.constant(audio))

    states = [tf.zeros(shape) for shape in state_shapes(CONFIG)]
    pieces = []
    for start in range(0, frames, chunk):
        out, states = forward(CONFIG, weights, tf.constant(audio[:, :, start : start + chunk]), states)
        pieces.append(out)
    streamed = tf.concat(pieces, axis=2)

    assert streamed.shape == batch.shape
    np.testing.assert_allclose(streamed.numpy(), batch.numpy(), rtol=1e-4, atol=1e-4)


def test_streaming_is_causal():
    """Changing a late frame must not alter an early output."""
    weights = init_weights(CONFIG, seed=7)
    audio = np.random.default_rng(2).standard_normal((1, 1, 128, CONFIG.n_mels)).astype("float32")
    altered = audio.copy()
    altered[:, :, 96:, :] += 5.0

    first, _ = forward(CONFIG, weights, tf.constant(audio))
    second, _ = forward(CONFIG, weights, tf.constant(altered))
    early = 96 // CONFIG.total_stride()
    np.testing.assert_allclose(first.numpy()[:, :, :early], second.numpy()[:, :, :early], atol=1e-5)


def test_split_segments_reproduce_the_whole_encoder():
    """Two segments run in sequence must equal the unsplit model."""
    weights = init_weights(CONFIG, seed=11)
    audio = np.random.default_rng(3).standard_normal((1, 1, 64, CONFIG.n_mels)).astype("float32")
    whole, _ = forward(CONFIG, weights, tf.constant(audio))

    cut = 2
    front, _ = forward(CONFIG, weights, tf.constant(audio), segment=(0, cut))
    back, _ = forward(CONFIG, weights, front, segment=(cut, len(CONFIG.blocks)))
    np.testing.assert_allclose(back.numpy(), whole.numpy(), rtol=1e-4, atol=1e-4)


def test_batch_mode_accepts_more_than_one_utterance():
    weights = init_weights(CONFIG, seed=5)
    out, _ = forward(CONFIG, weights, tf.zeros((4, 1, 64, CONFIG.n_mels)))
    assert out.shape[0] == 4


def test_trainable_returns_every_variable_once():
    from coral_speech.encoder import to_variables, trainable
    variables = trainable(to_variables(init_weights(CONFIG, seed=5)))
    assert len(variables) == len({id(v) for v in variables})
    assert all(isinstance(v, tf.Variable) for v in variables)
