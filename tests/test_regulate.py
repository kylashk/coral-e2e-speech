"""The text-to-mel model's host side: phonemes without blanks, and frames from durations.

A frame that lands on the wrong phoneme, or a duration that goes missing when
blanks are dropped, would show up only as a model that mumbles, so both are
held to exact counts here.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.regulate import drop_blanks, durations_from, frame_plan, regulate


def test_dropping_blanks_keeps_every_frame():
    tokens = np.array([0, 17, 0, 42, 0, 9, 0])
    durations = np.array([2, 5, 1, 7, 0, 4, 3])
    phonemes, merged = drop_blanks(tokens, durations)
    np.testing.assert_array_equal(phonemes, [17, 42, 9])
    np.testing.assert_array_equal(merged, [2 + 5, 1 + 7, 0 + 4 + 3])
    assert merged.sum() == durations.sum()


def test_regulated_frames_repeat_each_phoneme_for_its_duration():
    encodings = np.arange(12, dtype=np.float32).reshape(3, 4)
    frames = regulate(encodings, np.array([2, 0, 3]))
    assert frames.shape == (5, 4 + 1)
    np.testing.assert_array_equal(frames[:2, :4], np.repeat(encodings[:1], 2, axis=0))
    np.testing.assert_array_equal(frames[2:, :4], np.repeat(encodings[2:], 3, axis=0))


def test_position_counts_through_each_phoneme():
    position = regulate(np.zeros((2, 1), np.float32), np.array([2, 4]))[:, -1]
    np.testing.assert_allclose(position, [0.25, 0.75, 0.125, 0.375, 0.625, 0.875])


def test_the_frame_plan_is_what_regulation_gathers():
    """Training gathers with this plan on the GPU; the Pi regulates with it."""
    encodings = np.random.default_rng(1).standard_normal((4, 3)).astype(np.float32)
    durations = np.array([3, 0, 2, 5])
    index, position = frame_plan(durations)
    np.testing.assert_array_equal(np.concatenate([encodings[index], position[:, None]], axis=1),
                                  regulate(encodings, durations))


def test_predicted_durations_invert_the_training_target():
    """The model predicts log(1 + frames); the host turns that back into whole frames."""
    frames = np.array([1, 4, 17, 60])
    np.testing.assert_array_equal(durations_from(np.log1p(frames)), frames)


def test_every_predicted_phoneme_is_spoken():
    """No phoneme in the corpus lasts under 4 frames, and a model predicting none
    would hand the vocoder an empty mel."""
    np.testing.assert_array_equal(durations_from(np.array([-3.0, 0.0, 0.3])), [1, 1, 1])
