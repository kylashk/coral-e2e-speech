"""Downloads a LibriSpeech subset and writes a manifest.

The manifest is one JSON object per utterance with the audio path, the
normalised transcript and the duration. Duration comes from the FLAC header, so
building it does not decode any audio.
"""

import argparse
import concurrent.futures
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
        # filter= arrived in Python 3.12 and the Pi runs 3.11.
        if sys.version_info >= (3, 12):
            tar.extractall(ROOT, filter="data")
        else:
            tar.extractall(ROOT)
    return target


def _entry(audio: pathlib.Path, text: str) -> dict:
    info = soundfile.info(audio)
    return {
        "audio": str(audio.relative_to(ROOT)),
        "text": normalise(text),
        "duration": round(info.frames / info.samplerate, 3),
    }


def build_manifest(root: pathlib.Path, subset: str) -> pathlib.Path:
    """Reads every FLAC header and writes one JSON object per utterance.

    Header reads are parallel because the pod mounts this corpus over a network
    filesystem, where per-file latency rather than bandwidth is the cost. Serial
    reads took over ten minutes for train-clean-100.
    """
    pairs = []
    for transcript in sorted(root.rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            key, _, text = line.partition(" ")
            pairs.append((transcript.parent / f"{key}.flac", text))

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        entries = list(pool.map(lambda pair: _entry(*pair), pairs))

    out = ROOT / f"{subset}.jsonl"
    tmp = out.with_suffix(".jsonl.partial")
    with tmp.open("w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    tmp.replace(out)

    seconds = sum(e["duration"] for e in entries)
    print(f"  {out}: {len(entries):,} utterances, {seconds / 3600:.1f} hours")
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
