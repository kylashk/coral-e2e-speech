"""Frontend geometry tests. The frame rate is what every stride figure assumes."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.frontend import (
    HOP_SAMPLES,
    N_MELS,
    SAMPLE_RATE,
    CausalNormaliser,
    log_mel,
    mel_matrix,
    normalise_features,
)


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


def _features(frames: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((frames, N_MELS)) * 3.0 - 7.0).astype(np.float32)


def test_causal_normalisation_survives_chunk_boundaries():
    """The property streaming depends on: chunk size must not change the output."""
    features = _features(400)
    whole = CausalNormaliser().push(features)

    chunked = CausalNormaliser()
    pieces = np.concatenate([chunked.push(features[i : i + 8]) for i in range(0, 400, 8)])
    np.testing.assert_allclose(whole, pieces, rtol=1e-5, atol=1e-5)


def test_causal_normalisation_cannot_see_the_future():
    features = _features(200)
    changed = features.copy()
    changed[120:] += 50.0

    original = CausalNormaliser().push(features)
    perturbed = CausalNormaliser().push(changed)
    np.testing.assert_array_equal(original[:120], perturbed[:120])


def test_causal_normalisation_approaches_the_whole_utterance_answer():
    """Given enough history the running estimate should agree with the batch one."""
    features = _features(3000)
    causal = CausalNormaliser().push(features)
    batch = normalise_features(features)
    assert np.abs(causal[-500:] - batch[-500:]).mean() < 0.1


def test_causal_normalisation_starts_at_zero_rather_than_dividing_by_nothing():
    causal = CausalNormaliser().push(_features(4))
    assert np.isfinite(causal).all()
    np.testing.assert_array_equal(causal[0], np.zeros(N_MELS, dtype=np.float32))
