"""Downloads LJSpeech, resamples it to 16kHz and writes a manifest.

The vocoder trained on 251 LibriSpeech narrators sounds buzzy, and 3.90M
parameters spread over that many voices and recording conditions is a large
part of why (`results/m3_listening.md`). LJSpeech is one speaker in consistent
studio conditions, and it is the voice the text-to-speech model will use, so
the vocoder never has to reproduce anything else.

The corpus is 22,050Hz and the rest of this project is 16,000Hz. Resampling
happens once, here, rather than per crop during training.

The manifest uses LJSpeech's expanded transcription, the third column, because
`text.normalise` keeps letters and apostrophes only: raw "1885" would become
nothing, while "eighteen eighty-five" survives.
"""

import argparse
import concurrent.futures
import csv
import json
import pathlib
import sys
import tarfile
import urllib.request

import numpy as np
import soundfile
from scipy import signal

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import corpus_root
from coral_speech.frontend import SAMPLE_RATE
from coral_speech.text import normalise

URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
SOURCE_RATE = 22050
ROOT = corpus_root("ljspeech")


def resample(audio: np.ndarray) -> np.ndarray:
    """22,050Hz to 16,000Hz. The ratio is exactly 320/441, so no rounding is needed."""
    return signal.resample_poly(audio, 320, 441).astype(np.float32)


def entry(audio: pathlib.Path, text: str, root: pathlib.Path) -> dict:
    info = soundfile.info(audio)
    assert info.samplerate == SAMPLE_RATE, f"{audio} is {info.samplerate}Hz"
    return {
        "audio": str(audio.relative_to(root)),
        "text": normalise(text),
        "duration": round(info.frames / info.samplerate, 3),
    }


def download() -> pathlib.Path:
    archive = ROOT / "LJSpeech-1.1.tar.bz2"
    if archive.exists():
        print(f"  {archive} already present")
        return archive
    ROOT.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    return archive


def extract(archive: pathlib.Path) -> pathlib.Path:
    source = ROOT / "LJSpeech-1.1"
    if source.is_dir():
        print(f"  {source} already extracted")
        return source
    print(f"  extracting {archive.name}")
    with tarfile.open(archive) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(ROOT, filter="data")
        else:
            tar.extractall(ROOT)
    return source


def convert(source: pathlib.Path, workers: int) -> None:
    """Writes every utterance to ROOT/wavs at 16kHz, skipping ones already done."""
    targets = ROOT / "wavs"
    targets.mkdir(parents=True, exist_ok=True)
    pending = [w for w in sorted((source / "wavs").glob("*.wav")) if not (targets / w.name).exists()]
    if not pending:
        print(f"  {targets} already converted")
        return

    def one(path: pathlib.Path) -> None:
        audio, rate = soundfile.read(path, dtype="float32")
        assert rate == SOURCE_RATE, f"{path} is {rate}Hz, expected {SOURCE_RATE}"
        soundfile.write(targets / path.name, resample(audio), SAMPLE_RATE, subtype="PCM_16")

    print(f"  resampling {len(pending):,} files to {SAMPLE_RATE}Hz")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, pending))


def write_manifest(entries: list[dict], name: str) -> pathlib.Path:
    out = ROOT / f"{name}.jsonl"
    tmp = out.with_suffix(".jsonl.partial")
    with tmp.open("w") as f:
        for row in entries:
            f.write(json.dumps(row) + "\n")
    tmp.replace(out)

    seconds = sum(e["duration"] for e in entries)
    print(f"  {out}: {len(entries):,} utterances, {seconds / 3600:.1f} hours")
    return out


def build_manifests(source: pathlib.Path, held_out: int) -> None:
    """One manifest for everything, plus a train and dev split.

    The split is by utterance, not by crop. Sharing a speaker between the two
    is the point, since the vocoder only has to reproduce this one voice, but
    sharing an utterance would make the dev numbers measure memorisation.
    """
    with (source / "metadata.csv").open(newline="") as f:
        rows = list(csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE))

    entries = [entry(ROOT / "wavs" / f"{key}.wav", expanded, ROOT) for key, _, expanded in rows]
    write_manifest(entries, "ljspeech")
    write_manifest(entries[:-held_out], "ljspeech-train")
    write_manifest(entries[-held_out:], "ljspeech-dev")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--held-out", type=int, default=200, help="utterances kept for evaluation")
    args = parser.parse_args()

    source = extract(download())
    convert(source, args.workers)
    build_manifests(source, args.held_out)


if __name__ == "__main__":
    main()
