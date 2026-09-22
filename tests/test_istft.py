"""The spectral vocoder's host side must invert exactly what the graph would.

The Pi runs tflite-runtime without TensorFlow, so expansion and the inverse
transform are reimplemented in numpy. These hold that copy to the TensorFlow
original sample for sample, chunk boundaries included.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.frontend import HOP_SAMPLES, WINDOW_SAMPLES
from coral_speech.istft import BINS, LOG_CEIL, LOG_FLOOR, StreamingInverse, synthesis_window, unpack
from coral_speech.spectral import inverse_transform, pack


def spectrum_parts(frames: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    log_magnitude = rng.uniform(-8.0, 0.0, (frames, BINS)).astype(np.float32)
    angle = rng.uniform(-np.pi, np.pi, (frames, BINS))
    return log_magnitude, np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def test_the_window_matches_tensorflow():
    """TensorFlow builds its window in float32, measured 2.4e-7 (two ulps) from this one."""
    expected = tf.signal.inverse_stft_window_fn(HOP_SAMPLES)(WINDOW_SAMPLES, tf.float32).numpy()
    np.testing.assert_allclose(synthesis_window(), expected, atol=5e-7)


def test_streaming_inversion_matches_the_graph_across_chunk_boundaries():
    """53 frames in chunks of 16, so the last chunk is short and three boundaries are crossed."""
    log_magnitude, cosine, sine = spectrum_parts(53)
    magnitude = np.exp(log_magnitude)
    packed = np.concatenate([magnitude * cosine, magnitude * sine], axis=1)
    expected = inverse_transform(tf.constant(packed[None, None]))[0, 0, :, 0].numpy()

    inverse = StreamingInverse()
    pieces = [
        inverse.push(log_magnitude[s : s + 16], cosine[s : s + 16], sine[s : s + 16])
        for s in range(0, 53, 16)
    ]
    actual = np.concatenate([*pieces, inverse.flush()])
    assert actual.size == expected.size
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_each_push_returns_one_hop_per_frame():
    inverse = StreamingInverse()
    assert inverse.push(*spectrum_parts(16)).size == 16 * HOP_SAMPLES
    assert inverse.flush().size == WINDOW_SAMPLES - HOP_SAMPLES


def test_packing_fits_every_part_in_the_unit_range_and_unpacking_inverts_it():
    """One INT8 output has one scale, so every channel has to span the same range."""
    log_magnitude, cosine, sine = spectrum_parts(8)
    log_magnitude[0, 0], log_magnitude[0, 1] = LOG_FLOOR, LOG_CEIL
    packed = pack(*(tf.constant(part[None, None]) for part in (log_magnitude, cosine, sine)))
    packed = packed[0, 0].numpy()

    assert packed.shape == (8, 3 * BINS)
    assert np.abs(packed).max() <= 1.0 + 1e-6
    for actual, expected in zip(unpack(packed), (log_magnitude, cosine, sine)):
        np.testing.assert_allclose(actual, expected, atol=1e-5)
