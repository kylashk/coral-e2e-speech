"""The inverse-STFT head: the fixed transform, the shapes, and causality.

The transform is the part that has to be exactly right. It carries no learned
parameters, so if it does not reproduce tf.signal.inverse_stft then every
comparison against a target spectrum is measuring the wrong thing, and the
network would spend its capacity correcting a bug.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.encoder import trainable
from coral_speech.frontend import HOP_SAMPLES, N_FFT, WINDOW_SAMPLES
from coral_speech.spectral import (
    BINS,
    SpectralConfig,
    forward,
    init_weights,
    inverse_transform,
    inverse_kernel,
    parameter_count,
    samples_for,
    zero_states,
)

TEST_CONFIG = SpectralConfig(channels=32, dilations=(1, 3))


def spectrum(frames: int, seed: int) -> tf.Tensor:
    """A spectrum shaped as the head emits it: real and imaginary, interleaved by block."""
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((1, 1, frames, 2 * BINS)).astype(np.float32)
    return tf.constant(values)


def mels(frames: int, seed: int) -> tf.Tensor:
    rng = np.random.default_rng(seed)
    return tf.constant(rng.standard_normal((1, 1, frames, 64)).astype(np.float32))


def test_the_inverse_transform_matches_tensorflow():
    """The whole design rests on this: overlap-add as one transposed convolution."""
    frames = 12
    packed = spectrum(frames, seed=0)
    real, imaginary = packed[0, 0, :, :BINS], packed[0, 0, :, BINS:]
    reference = tf.signal.inverse_stft(
        tf.complex(real, imaginary), WINDOW_SAMPLES, HOP_SAMPLES, N_FFT,
        window_fn=tf.signal.inverse_stft_window_fn(HOP_SAMPLES),
    ).numpy()

    ours = inverse_transform(packed).numpy()[0, 0, :, 0]
    shared = min(ours.size, reference.size)
    assert np.abs(reference).max() > 0.1, "the fixture must produce a signal worth comparing"
    np.testing.assert_allclose(ours[:shared], reference[:shared], atol=1e-6)


def test_the_transform_carries_no_learned_parameters():
    """It is a constant, so it must not appear in the weight tree."""
    weights = init_weights(TEST_CONFIG)
    assert "inverse" not in weights
    assert sum(int(np.prod(w.shape)) for w in trainable(weights)) == parameter_count(TEST_CONFIG)["total"]


def test_the_kernel_is_the_shape_a_transposed_convolution_takes():
    kernel = inverse_kernel()
    assert kernel.shape == (1, WINDOW_SAMPLES, 1, 2 * BINS)


def test_audio_length_follows_the_frame_count():
    for frames in (8, 16, 128):
        assert samples_for(frames) == (frames - 1) * HOP_SAMPLES + WINDOW_SAMPLES
        assert inverse_transform(spectrum(frames, seed=1)).shape[2] == samples_for(frames)


def test_the_head_emits_a_spectrum_per_frame():
    packed, _ = forward(TEST_CONFIG, init_weights(TEST_CONFIG), mels(16, seed=2))
    assert tuple(packed.shape) == (1, 1, 16, 2 * BINS)


def test_streaming_in_chunks_matches_the_whole_segment():
    """The Pi runs chunks with state; training runs segments. They must agree."""
    weights = init_weights(TEST_CONFIG, seed=3)
    features = mels(24, seed=4)
    whole, _ = forward(TEST_CONFIG, weights, features)

    states, pieces = zero_states(TEST_CONFIG), []
    for start in range(0, 24, 8):
        piece, states = forward(TEST_CONFIG, weights, features[:, :, start : start + 8], states)
        pieces.append(piece)
    np.testing.assert_allclose(whole.numpy(), tf.concat(pieces, axis=2).numpy(), atol=1e-5)


def test_a_later_frame_cannot_change_an_earlier_one():
    weights = init_weights(TEST_CONFIG, seed=5)
    features = mels(16, seed=6).numpy()
    before, _ = forward(TEST_CONFIG, weights, tf.constant(features))

    features[0, 0, 12:] += 10.0
    after, _ = forward(TEST_CONFIG, weights, tf.constant(features))
    np.testing.assert_allclose(before.numpy()[:, :, :12], after.numpy()[:, :, :12], atol=1e-5)


def test_magnitude_is_carried_as_a_logarithm():
    """Linear magnitude through 8 bits costs 1.42 mel against 0.016 (results/m3_phase.md)."""
    weights = init_weights(TEST_CONFIG, seed=7)
    packed, _ = forward(TEST_CONFIG, weights, mels(8, seed=8), return_parts=True)
    log_magnitude, cosine, sine = packed
    assert tuple(log_magnitude.shape) == (1, 1, 8, BINS)
    assert float(tf.reduce_max(tf.abs(cosine))) <= 1.0
    assert float(tf.reduce_max(tf.abs(sine))) <= 1.0


def test_the_magnitude_cannot_overflow_the_exponential():
    """An unbounded head fed exp and reached NaN inside 250 training steps."""
    from coral_speech.spectral import LOG_CEIL, LOG_FLOOR

    weights = init_weights(TEST_CONFIG, seed=9)
    # Weights large enough that an unclamped head would produce hundreds.
    weights["magnitude"] = weights["magnitude"] * 500.0
    parts, _ = forward(TEST_CONFIG, weights, mels(8, seed=10), return_parts=True)
    log_magnitude = parts[0]

    assert float(tf.reduce_max(log_magnitude)) <= LOG_CEIL
    assert float(tf.reduce_min(log_magnitude)) >= LOG_FLOOR
    packed, _ = forward(TEST_CONFIG, weights, mels(8, seed=10))
    assert np.isfinite(packed.numpy()).all()


def test_a_tap_sees_every_point_int8_has_to_cover():
    seen = []
    forward(TEST_CONFIG, init_weights(TEST_CONFIG, seed=11), mels(8, seed=12),
            tap=lambda x, name: seen.append(name) or x)
    blocks = [f"block{i}/{part}" for i in range(len(TEST_CONFIG.dilations))
              for part in ("dilated", "pointwise", "sum")]
    assert seen == ["prologue", *blocks]


def test_an_identity_tap_changes_nothing():
    weights = init_weights(TEST_CONFIG, seed=13)
    plain, _ = forward(TEST_CONFIG, weights, mels(8, seed=14))
    tapped, _ = forward(TEST_CONFIG, weights, mels(8, seed=14), tap=lambda x, name: x)
    np.testing.assert_array_equal(plain.numpy(), tapped.numpy())


def test_the_phase_heads_are_bounded_before_tanh():
    """A wide pre-tanh range cost INT8 a 0.45 step where tanh spans about -2 to 2."""
    from coral_speech.spectral import TANH_LIMIT

    weights = init_weights(TEST_CONFIG, seed=15)
    weights["cosine"] = weights["cosine"] * 500.0
    parts, _ = forward(TEST_CONFIG, weights, mels(8, seed=16), return_parts=True)
    assert float(tf.reduce_max(tf.abs(parts[1]))) <= np.tanh(TANH_LIMIT) + 1e-6
