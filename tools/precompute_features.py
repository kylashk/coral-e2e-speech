"""Computes log-mel features once and stores them in a flat memory-mapped array.

Training reads each utterance a few hundred times over a run. Recomputing the
filterbank every epoch pins the CPU and starves the GPU: measured at 0.52
steps/s on a 4090, barely three times what a laptop CPU managed, with the GPU
idle. Precomputing turns the data pipeline into an array slice.

Features are stored as float16. They are mean and variance normalised per
utterance, so values sit near unit scale where float16 has ample precision, and
the corpus halves to about 4.6GB.
"""

import argparse
import concurrent.futures
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import ROOT, features_for, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rows = load_manifest(args.subset, max_duration=1e9)
    print(f"{len(rows):,} utterances")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        features = list(pool.map(features_for, rows))

    lengths = np.array([f.shape[0] for f in features], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    total, mels = int(offsets[-1]), features[0].shape[1]

    store = ROOT / f"{args.subset}.features.f16"
    array = np.memmap(store, dtype=np.float16, mode="w+", shape=(total, mels))
    for feature, start in zip(features, offsets):
        array[start : start + feature.shape[0]] = feature.astype(np.float16)
    array.flush()

    index = ROOT / f"{args.subset}.index.npz"
    np.savez(index, offsets=offsets, lengths=lengths, mels=mels)
    print(f"{store}: {total:,} frames x {mels} mels, {store.stat().st_size / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
