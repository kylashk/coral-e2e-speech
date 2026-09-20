"""LJSpeech preparation: resampling to 16kHz and the manifest the trainers read.

LJSpeech is 22,050Hz and everything here runs at 16,000. Resampling is the one
step that can quietly damage the audio the vocoder learns to imitate, so it is
checked against a signal whose correct answer is known rather than only for
shape.
"""

import json
import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tools"))
from coral_speech.data import corpus_root
from coral_speech.frontend import SAMPLE_RATE
from fetch_ljspeech import SOURCE_RATE, entry, resample


def tone(frequency: float, seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return np.sin(2 * np.pi * frequency * t).astype(np.float32)


def test_resampling_keeps_the_tone_it_was_given():
    """A 440Hz tone must still be 440Hz, and at the new length."""
    resampled = resample(tone(440.0, 1.0, SOURCE_RATE))
    assert abs(resampled.size - SAMPLE_RATE) <= 1

    spectrum = np.abs(np.fft.rfft(resampled * np.hanning(resampled.size)))
    peak = np.fft.rfftfreq(resampled.size, 1 / SAMPLE_RATE)[np.argmax(spectrum)]
    assert abs(peak - 440.0) < 2.0, f"tone moved to {peak:.1f}Hz"


def test_resampling_removes_what_16khz_cannot_hold():
    """A 9kHz tone is above the new Nyquist, so it must be filtered out, not aliased down.

    Measured away from the ends: the anti-alias filter rings where the signal
    starts and stops, which is its own transient and not aliasing.
    """
    resampled = resample(tone(9000.0, 1.0, SOURCE_RATE))
    steady = resampled[1000:-1000]
    assert np.abs(steady).max() < 0.05, "energy above 8kHz survived as an alias"


def test_resampling_leaves_quiet_audio_quiet():
    silence = np.zeros(SOURCE_RATE, dtype=np.float32)
    assert np.abs(resample(silence)).max() == 0.0


def test_the_manifest_row_matches_what_load_manifest_expects(tmp_path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    audio = tone(300.0, 0.75, SAMPLE_RATE)
    soundfile.write(wavs / "LJ001-0001.wav", audio, SAMPLE_RATE)

    row = entry(wavs / "LJ001-0001.wav", "Mr. Quilter's manner, in 1885.", tmp_path)
    assert row["audio"] == "wavs/LJ001-0001.wav"
    # normalise keeps letters and apostrophes only, which is why the manifest is
    # built from LJSpeech's expanded transcription column, not its raw one.
    assert row["text"] == "MR QUILTER'S MANNER IN"
    assert abs(row["duration"] - 0.75) < 0.01
    json.dumps(row)


def test_the_dev_split_shares_the_speaker_but_no_utterance(tmp_path, monkeypatch):
    """Sharing the voice is the point; sharing an utterance would measure memorisation."""
    import fetch_ljspeech

    wavs = tmp_path / "wavs"
    wavs.mkdir()
    keys = [f"LJ001-{i:04d}" for i in range(10)]
    for key in keys:
        soundfile.write(wavs / f"{key}.wav", tone(300.0, 0.2, SAMPLE_RATE), SAMPLE_RATE)
    (tmp_path / "metadata.csv").write_text(
        "\n".join(f"{key}|raw {key}|expanded {key}" for key in keys) + "\n"
    )
    monkeypatch.setattr(fetch_ljspeech, "ROOT", tmp_path)

    fetch_ljspeech.build_manifests(tmp_path, held_out=3)
    read = lambda name: [json.loads(l) for l in (tmp_path / name).read_text().splitlines()]
    train, dev, whole = read("ljspeech-train.jsonl"), read("ljspeech-dev.jsonl"), read("ljspeech.jsonl")

    assert len(train) == 7 and len(dev) == 3 and len(whole) == 10
    assert not {r["audio"] for r in train} & {r["audio"] for r in dev}
    assert [r["audio"] for r in train + dev] == [r["audio"] for r in whole]


def test_ljspeech_has_its_own_corpus_root():
    """Manifests and memmaps must not land in the LibriSpeech directory."""
    assert corpus_root("ljspeech") == pathlib.Path("data/ljspeech")
    assert corpus_root("train-clean-100") == pathlib.Path("data/librispeech")
