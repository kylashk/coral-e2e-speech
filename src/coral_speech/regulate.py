"""The text-to-mel model's host side: phonemes without blanks, and frames from durations.

Neither is learned, so both run on the host (ADR 0011), in numpy, because the
Pi runs tflite-runtime without TensorFlow.
"""

import numpy as np

BLANK = 0


def drop_blanks(tokens: np.ndarray, durations: np.ndarray):
    """Inflect's tokens, which put a blank around every symbol, to phonemes alone.

    Each blank's frames go to the phoneme after it, and the final blank's to
    the last phoneme, so no frame is lost.
    """
    assert tokens.size % 2 == 1 and (tokens[::2] == BLANK).all(), "expected a blank around every symbol"
    merged = durations[1::2] + durations[:-1:2]
    merged[-1] += durations[-1]
    return tokens[1::2], merged


def frame_plan(durations: np.ndarray):
    """Each frame's phoneme index and its position within that phoneme.

    Position is the frame's centre as a fraction of its phoneme, so a
    convolutional decoder knows how far through a long vowel it is. Training
    gathers encodings with this plan on the GPU; `regulate` applies it here.
    """
    index = np.repeat(np.arange(durations.size), durations)
    starts = np.repeat(np.cumsum(durations) - durations, durations)
    position = (np.arange(index.size) - starts + 0.5) / durations[index]
    return index, position.astype(np.float32)


def regulate(encodings: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(phonemes, channels) to (frames, channels + 1), with position within each phoneme last."""
    index, position = frame_plan(durations)
    return np.concatenate([encodings[index], position[:, None].astype(encodings.dtype)], axis=1)


def durations_from(log_durations: np.ndarray) -> np.ndarray:
    """The duration head's log(1 + frames) back to whole frames, at least one each.

    Every phoneme is spoken: none in the corpus lasts under 4 frames, and a
    model that predicted none would hand the vocoder an empty mel.
    """
    return np.maximum(np.round(np.expm1(log_durations)), 1).astype(np.int64)
