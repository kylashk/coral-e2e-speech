"""The evaluation pair a listener compares by ear.

The trainer wrote the whole dev crop as the reference while the generated file
dropped the leading receptive field, so every pair was offset by 1.21 seconds
and no A/B lined up. The samples are the only thing that decides this model, so
the pair has to cover the same span.
"""

import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.frontend import SAMPLE_RATE
from train_spectral import write_samples


def test_each_pair_covers_the_same_span(tmp_path):
    rng = np.random.default_rng(0)
    generated = rng.uniform(-0.5, 0.5, (3, 8000)).astype(np.float32)
    target = rng.uniform(-0.5, 0.5, (3, 8000)).astype(np.float32)

    write_samples(tmp_path, generated, target, 2)

    for i in range(2):
        rendered, rate = soundfile.read(tmp_path / f"{i}_generated.wav", dtype="float32")
        reference, _ = soundfile.read(tmp_path / f"{i}_reference.wav", dtype="float32")
        assert rate == SAMPLE_RATE
        assert rendered.size == reference.size, "the pair is offset, so the A/B is not aligned"
        assert np.allclose(reference, target[i], atol=1e-4), "reference is not the scored span"


def test_it_writes_only_the_requested_count(tmp_path):
    audio = np.zeros((4, 800), dtype=np.float32)
    write_samples(tmp_path, audio, audio, 2)
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == [
        "0_generated.wav", "0_reference.wav", "1_generated.wav", "1_reference.wav"
    ]
