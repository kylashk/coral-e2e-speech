"""μ-law companding for the vocoder's 8-bit output."""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.companding import compress, expand
from coral_speech.vocoder_training import expand_tf


def test_expansion_undoes_compression():
    signal = np.linspace(-1, 1, 2001, dtype=np.float32)
    np.testing.assert_allclose(expand(compress(signal, 255), 255), signal, atol=1e-5)


def test_compression_stays_inside_the_range_tanh_produces():
    signal = np.linspace(-1, 1, 2001, dtype=np.float32)
    assert np.abs(compress(signal, 255)).max() <= 1.0


def test_tensorflow_and_numpy_expansion_agree():
    companded = np.linspace(-1, 1, 501, dtype=np.float32)
    np.testing.assert_allclose(
        expand_tf(tf.constant(companded), 255).numpy(), expand(companded, 255), rtol=1e-5, atol=1e-6
    )


def test_quiet_audio_keeps_its_detail_through_eight_bits():
    """The reason for companding: 256 levels spent logarithmically rather than linearly."""
    t = np.arange(16000) / 16000
    quiet = (0.01 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    step = 1 / 128

    def snr_db(estimate):
        return 10 * np.log10(np.sum(quiet**2) / np.sum((quiet - estimate) ** 2))

    linear = np.round(quiet / step) * step
    companded = expand(np.round(compress(quiet, 255) / step) * step, 255)
    assert snr_db(companded) > snr_db(linear) + 15
