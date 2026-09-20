"""Decodes a LibriSpeech subset once into a flat memory-mapped int16 array.

The vocoder trains on short random crops, and decoding FLAC to reach a crop in
the middle of an utterance means decoding everything before it. A raw array
turns every crop into a slice. Log-mel features are not stored: they are computed
on the GPU from each crop by vocoder_training.log_mel_tf, which a test holds to
the frontend the Pi runs.

Lengths come from FLAC headers so the array is allocated once and each utterance
written into its own slice, for the same memory reason as precompute_features.py.
"""

import argparse
import concurrent.futures
import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import corpus_root, load_manifest
from coral_speech.frontend import SAMPLE_RATE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    rows = load_manifest(args.subset, max_duration=1e9)
    root = corpus_root(args.subset)
    print(f"{len(rows):,} utterances", flush=True)

    def samples(row: dict) -> int:
        return soundfile.info(root / row["audio"]).frames

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        lengths = np.fromiter(pool.map(samples, rows), dtype=np.int64, count=len(rows))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    total = int(offsets[-1])
    print(f"{total / SAMPLE_RATE / 3600:.1f} hours, allocating {total * 2 / 1e9:.2f}GB", flush=True)

    store = root / f"{args.subset}.audio.i16"
    array = np.memmap(store, dtype=np.int16, mode="w+", shape=(total,))

    def fill(index: int) -> None:
        audio, rate = soundfile.read(root / rows[index]["audio"], dtype="int16")
        assert rate == SAMPLE_RATE, f"{rows[index]['audio']} is {rate}Hz"
        assert audio.size == lengths[index], (
            f"{rows[index]['audio']}: header said {lengths[index]} samples, decoded {audio.size}"
        )
        array[offsets[index] : offsets[index] + audio.size] = audio

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(fill, range(len(rows))):
            done += 1
            if done % 5_000 == 0:
                print(f"  {done:,}/{len(rows):,}", flush=True)
    array.flush()

    np.savez(root / f"{args.subset}.audio_index.npz", offsets=offsets, lengths=lengths)
    print(f"{store}: {total:,} samples, {store.stat().st_size / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
