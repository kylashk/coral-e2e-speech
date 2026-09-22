"""Resampling and corpus routing for the synthesised corpus.

The Inflect package itself is not importable here, and is not what these check.
What matters locally is that 24kHz becomes 16kHz without aliasing, and that a
synthesised corpus does not land in another corpus's directory.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.data import corpus_root
from coral_speech.frontend import SAMPLE_RATE
from coral_speech.text import speakable
from synthesise_inflect import SOURCE_RATE, resample


def tone(frequency: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SOURCE_RATE * seconds)) / SOURCE_RATE
    return np.sin(2 * np.pi * frequency * t).astype(np.float32)


def test_resampling_keeps_the_tone_and_the_length():
    resampled = resample(tone(440.0))
    assert abs(resampled.size - SAMPLE_RATE) <= 1

    spectrum = np.abs(np.fft.rfft(resampled * np.hanning(resampled.size)))
    peak = np.fft.rfftfreq(resampled.size, 1 / SAMPLE_RATE)[np.argmax(spectrum)]
    assert abs(peak - 440.0) < 2.0, f"tone moved to {peak:.1f}Hz"


def test_resampling_removes_what_16khz_cannot_hold():
    """Measured away from the ends, where the anti-alias filter rings."""
    steady = resample(tone(10_000.0))[1000:-1000]
    assert np.abs(steady).max() < 0.05, "energy above 8kHz survived as an alias"


def test_all_caps_transcripts_are_made_speakable():
    """espeak-ng reads an all-caps token as an initialism and spells it out.

    The first corpus was synthesised from LibriSpeech transcripts, which are
    uppercase, so every utterance came out letter by letter and 3.3x too long.
    """
    assert speakable("MISTER QUILTER IS THE APOSTLE") == "Mister quilter is the apostle"
    assert speakable("NOR IS MISTER QUILTER'S MANNER") == "Nor is mister quilter's manner"


def test_normally_cased_text_is_left_alone():
    text = "The birch canoe slid on the smooth planks."
    assert speakable(text) == text


def test_the_synthesised_corpus_has_its_own_root():
    assert corpus_root("inflect") == pathlib.Path("data/inflect")
    assert corpus_root("inflect-train") == pathlib.Path("data/inflect")
    assert corpus_root("ljspeech-dev") == pathlib.Path("data/ljspeech")
    assert corpus_root("train-clean-100") == pathlib.Path("data/librispeech")
