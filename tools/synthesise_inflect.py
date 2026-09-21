"""Synthesises a corpus with Inflect, to test whether the target audio is the limit.

Four attempts have moved the vocoder's numbers and left its character alone:
a different corpus, a different architecture, discriminators, and a lower
adversarial weight (`results/m3_spectral_train.md`). What none of them changed
is what the model is asked to reproduce: real recordings, whose fine structure
carries microphone noise, breath and room.

Inflect-Micro-v2 is an open-weight TTS at 9.36M parameters whose output sounds
good and is synthetic, so it has no recording noise at all. Training our
vocoder on its speech asks a narrower question than "is our model good": can
this architecture reproduce audio that is known to be easy? If it can, the
limit was the target. If it cannot, the limit is ours, and we will have ruled
out a whole class of explanation cheaply.

Inflect is Apache-2.0 (github.com/owenawsong/Inflect). Its model card asks that
synthetic speech be disclosed where it could mislead; everything here is
labelled as synthesised, in the manifest and in the directory name.

Runs where torch and the Inflect package are installed, which is the pod rather
than the Pi. Output is 24kHz and resampled to 16kHz, exactly 2/3.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import soundfile
from scipy import signal

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import corpus_root, load_manifest
from coral_speech.frontend import SAMPLE_RATE
from coral_speech.text import normalise

SOURCE_RATE = 24000
ROOT = corpus_root("inflect")


def resample(audio: np.ndarray) -> np.ndarray:
    """24,000Hz to 16,000Hz, a ratio of exactly 2/3."""
    return signal.resample_poly(audio, 2, 3).astype(np.float32)


def speakable(text: str) -> str:
    """Casing the phonemiser reads as words rather than as letters.

    espeak-ng treats an all-caps token as an initialism and spells it out.
    LibriSpeech transcripts are uppercase, so the first corpus came out letter
    by letter and 3.3 times too long (`results/m3_inflect_corpus.md`).
    """
    return text.capitalize() if text.isupper() else text


def texts(subset: str, count: int) -> list[str]:
    """Sentences to speak, taken from a manifest so the content matches real speech."""
    rows = load_manifest(subset, max_duration=1e9)
    return [row["text"] for row in rows[:count]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="downloaded Inflect-Micro-v2")
    parser.add_argument("--text-subset", default="ljspeech", help="manifest to take sentences from")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--held-out", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sys.path.insert(0, args.model_dir)
    from inference import InflectTTS

    tts = InflectTTS(args.model_dir, device=args.device)
    wavs = ROOT / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)

    entries = []
    for index, text in enumerate(texts(args.text_subset, args.count)):
        path = wavs / f"inflect-{index:05d}.wav"
        if not path.exists():
            rate, waveform = tts.synthesize(
                speakable(text), speed=1.0, variation=0.667, seed=args.seed
            )
            assert rate == SOURCE_RATE, f"expected {SOURCE_RATE}Hz from Inflect, got {rate}"
            soundfile.write(path, resample(np.asarray(waveform)), SAMPLE_RATE, subtype="PCM_16")
        info = soundfile.info(path)
        entries.append({
            "audio": str(path.relative_to(ROOT)),
            "text": normalise(text),
            "duration": round(info.frames / info.samplerate, 3),
            "synthetic": "Inflect-Micro-v2",
        })
        if (index + 1) % 250 == 0:
            print(f"  {index + 1:,}/{args.count:,}", flush=True)

    for name, rows in (("inflect", entries),
                       ("inflect-train", entries[: -args.held_out]),
                       ("inflect-dev", entries[-args.held_out :])):
        out = ROOT / f"{name}.jsonl"
        tmp = out.with_suffix(".jsonl.partial")
        with tmp.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        tmp.replace(out)
        seconds = sum(r["duration"] for r in rows)
        print(f"  {out}: {len(rows):,} utterances, {seconds / 3600:.1f} hours")


if __name__ == "__main__":
    main()
