"""Computes log-mel features once and stores them in a flat memory-mapped array.

Training reads each utterance a few hundred times over a run. Recomputing the
filterbank every epoch pins the CPU and starves the GPU: measured at 0.52
steps/s on a 4090, barely three times what a laptop CPU managed, with the GPU
idle. Precomputing turns the data pipeline into an array slice.

Features are stored as float16. They are mean and variance normalised per
utterance, so values sit near unit scale where float16 has ample precision, and
the corpus halves in size.

Frame counts come from FLAC headers first so the output array can be allocated
up front and each utterance written straight into its own slice. An earlier
version collected every utterance in a list before writing, which needed about
33GB of float32 for train-clean-360 and would not fit in a 47GiB container.
"""

import argparse
import concurrent.futures
import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import ROOT, features_for, load_manifest
from coral_speech.frontend import HOP_SAMPLES, N_MELS, WINDOW_SAMPLES


def frame_count(row: dict) -> int:
    """Frames log_mel will produce, read from the header without decoding."""
    samples = max(soundfile.info(ROOT / row["audio"]).frames, WINDOW_SAMPLES)
    return 1 + (samples - WINDOW_SAMPLES) // HOP_SAMPLES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    rows = load_manifest(args.subset, max_duration=1e9)
    print(f"{len(rows):,} utterances", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        lengths = np.fromiter(pool.map(frame_count, rows), dtype=np.int64, count=len(rows))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    total = int(offsets[-1])
    print(f"{total:,} frames, allocating {total * N_MELS * 2 / 1e9:.2f}GB", flush=True)

    store = ROOT / f"{args.subset}.features.f16"
    array = np.memmap(store, dtype=np.float16, mode="w+", shape=(total, N_MELS))

    def fill(index: int) -> None:
        features = features_for(rows[index])
        expected = int(lengths[index])
        assert features.shape[0] == expected, (
            f"{rows[index]['audio']}: header predicted {expected} frames, "
            f"log_mel produced {features.shape[0]}"
        )
        array[offsets[index] : offsets[index] + expected] = features.astype(np.float16)

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(fill, range(len(rows))):
            done += 1
            if done % 10_000 == 0:
                print(f"  {done:,}/{len(rows):,}", flush=True)
    array.flush()

    np.savez(ROOT / f"{args.subset}.index.npz", offsets=offsets, lengths=lengths, mels=N_MELS)
    print(f"{store}: {total:,} frames x {N_MELS} mels, {store.stat().st_size / 1e9:.2f}GB")


if __name__ == "__main__":
    main()
