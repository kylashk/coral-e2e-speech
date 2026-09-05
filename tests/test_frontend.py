"""Frontend geometry tests. The frame rate is what every stride figure assumes."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.frontend import HOP_SAMPLES, N_MELS, SAMPLE_RATE, log_mel, mel_matrix


def test_one_second_of_audio_gives_about_one_hundred_frames():
    features = log_mel(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert features.shape[1] == N_MELS
    assert abs(features.shape[0] - 100) <= 2


def test_hop_is_ten_milliseconds():
    assert HOP_SAMPLES == 160


def test_filterbank_rows_are_normalised_triangles():
    mel = mel_matrix()
    assert mel.shape[1] == N_MELS
    assert (mel >= 0).all()
    assert (mel.sum(0) > 0).all(), "every mel band must receive energy"


def test_louder_audio_gives_larger_features():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(SAMPLE_RATE).astype(np.float32)
    assert log_mel(audio * 4).mean() > log_mel(audio).mean()
