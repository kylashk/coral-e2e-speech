"""Downloads a LibriSpeech subset and writes a manifest.

The manifest is one JSON object per utterance with the audio path, the
normalised transcript and the duration. Duration comes from the FLAC header, so
building it does not decode any audio.
"""

import argparse
import json
import pathlib
import sys
import tarfile
import urllib.request

import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.text import normalise

BASE = "https://www.openslr.org/resources/12"
SUBSETS = {
    "dev-clean": "dev-clean.tar.gz",
    "test-clean": "test-clean.tar.gz",
    "train-clean-100": "train-clean-100.tar.gz",
    "train-clean-360": "train-clean-360.tar.gz",
}
ROOT = pathlib.Path("data/librispeech")


def download(subset: str) -> pathlib.Path:
    archive = ROOT / SUBSETS[subset]
    if archive.exists():
        print(f"  {archive} already present")
        return archive
    ROOT.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{SUBSETS[subset]}"
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, archive)
    return archive


def extract(archive: pathlib.Path, subset: str) -> pathlib.Path:
    target = ROOT / "LibriSpeech" / subset
    if target.is_dir():
        print(f"  {target} already extracted")
        return target
    print(f"  extracting {archive.name}")
    with tarfile.open(archive) as tar:
        tar.extractall(ROOT, filter="data")
    return target


def build_manifest(root: pathlib.Path, subset: str) -> pathlib.Path:
    out = ROOT / f"{subset}.jsonl"
    count, seconds = 0, 0.0
    with out.open("w") as f:
        for transcript in sorted(root.rglob("*.trans.txt")):
            for line in transcript.read_text().splitlines():
                key, _, text = line.partition(" ")
                audio = transcript.parent / f"{key}.flac"
                info = soundfile.info(audio)
                duration = info.frames / info.samplerate
                f.write(json.dumps({
                    "audio": str(audio.relative_to(ROOT)),
                    "text": normalise(text),
                    "duration": round(duration, 3),
                }) + "\n")
                count += 1
                seconds += duration
    print(f"  {out}: {count:,} utterances, {seconds / 3600:.1f} hours")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("subset", choices=sorted(SUBSETS))
    args = parser.parse_args()

    archive = download(args.subset)
    root = extract(archive, args.subset)
    build_manifest(root, args.subset)


if __name__ == "__main__":
    main()
