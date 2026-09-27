"""The text-to-mel trainer's batches, and its regulation against the host's.

Training regulates on the GPU with a gather; the Pi regulates in numpy. If the
two disagreed about which frame belongs to which phoneme, or about what lies
past the end of an utterance, the model would learn one alignment and be
served another.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.regulate import regulate
from coral_speech.text_to_mel import TextToMelConfig
from train_text_to_mel import make_batch, regulated_frames

CONFIG = TextToMelConfig(symbols=10, max_phonemes=6, channels=4, encoder_blocks=1,
                         decoder_dilations=(1,), lookahead=2, n_mels=8)


def row(phonemes, durations):
    return {"phonemes": np.array(phonemes), "durations": np.array(durations),
            "mels": np.zeros((sum(durations), CONFIG.n_mels), np.float16), "audio": "x.wav"}


def test_a_batch_pads_and_masks_each_utterance():
    batch = make_batch([row([3, 5], [2, 3]), row([1, 2, 4], [1, 1, 1])], CONFIG)
    assert batch["mels"].shape == (2, 5, CONFIG.n_mels)
    np.testing.assert_array_equal(batch["frame_mask"].sum(axis=1), [5, 3])
    np.testing.assert_array_equal(batch["phoneme_mask"].sum(axis=1), [2, 3])
    np.testing.assert_array_equal(batch["ids"][1], [1, 2, 4, 0, 0, 0])
    np.testing.assert_allclose(batch["log_durations"][0, :2], np.log1p([2, 3]))


def test_training_regulates_exactly_as_the_host_does():
    rows = [row([3, 5, 7], [2, 0, 4]), row([1, 2], [1, 2])]
    batch = make_batch(rows, CONFIG)
    encodings = np.random.default_rng(0).standard_normal(
        (2, 1, CONFIG.max_phonemes, CONFIG.channels)).astype(np.float32)
    frames = regulated_frames(tf.constant(encodings), batch).numpy()[:, 0]

    for i, r in enumerate(rows):
        count = r["durations"].sum()
        np.testing.assert_allclose(frames[i, :count], regulate(encodings[i, 0], r["durations"]), atol=1e-6)
        assert not frames[i, count:].any(), "frames past the end must be zero, as the Pi pads them"
