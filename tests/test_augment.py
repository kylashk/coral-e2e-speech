"""SpecAugment tests. The clamp to true length is the part that matters."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.augment import spec_augment


def test_masking_zeroes_some_values_but_not_all():
    rng = np.random.default_rng(0)
    features = np.ones((4, 1, 200, 64), dtype=np.float32)
    out = spec_augment(features, np.full(4, 200), rng)
    assert (out == 0).any(), "nothing was masked"
    assert (out != 0).any(), "everything was masked"


def test_time_masks_stay_inside_the_true_length():
    """A short utterance in a long padded batch must not have padding masked."""
    rng = np.random.default_rng(1)
    features = np.ones((1, 1, 400, 64), dtype=np.float32)
    features[0, 0, 50:] = 7.0  # padding region, marked so it is identifiable
    spec_augment(features, np.array([50]), rng)
    masked_padding = (features[0, :, 50:, :] == 0).sum()
    frequency_bands = (features[0, 0, 60] == 0).sum()
    assert masked_padding == frequency_bands * (400 - 50), "a time mask reached into padding"


def test_zero_length_utterance_does_not_crash():
    rng = np.random.default_rng(2)
    spec_augment(np.ones((1, 1, 10, 64), dtype=np.float32), np.array([0]), rng)
