"""SpecAugment, applied to log-mel features during training.

Masking whole frequency bands and time spans is what stops a model this size
from memorising 100 hours of read speech. Masks are applied in place on the
padded batch, and time masks are clamped to each utterance's true length so
padding is never counted as a mask.
"""

import numpy as np

FREQ_MASKS = 2
FREQ_WIDTH = 12
TIME_MASKS = 2
TIME_FRACTION = 0.05


def spec_augment(features: np.ndarray, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Masks bands and spans of a (batch, 1, time, mels) feature array in place."""
    batch, _, _, mels = features.shape
    for i in range(batch):
        length = int(lengths[i])
        for _ in range(FREQ_MASKS):
            width = int(rng.integers(0, FREQ_WIDTH + 1))
            if width:
                start = int(rng.integers(0, max(1, mels - width)))
                features[i, 0, :, start : start + width] = 0.0

        span = int(length * TIME_FRACTION)
        for _ in range(TIME_MASKS):
            width = int(rng.integers(0, span + 1)) if span else 0
            if width:
                start = int(rng.integers(0, max(1, length - width)))
                features[i, 0, start : start + width, :] = 0.0
    return features
