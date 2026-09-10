"""Measures the mean and variance of log-mel features over the training corpus.

CausalNormaliser starts an utterance knowing nothing, so its first second is
normalised by statistics gathered from almost no audio. Seeding it with the
corpus average gives it somewhere sensible to start from and something to fall
back on when a speaker pauses.

Statistics come from the training data only. Taking them from dev or test would
leak information the model is not supposed to have at inference time.
"""

import argparse
import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import load_manifest
from coral_speech.frontend import N_MELS, log_mel

OUT = pathlib.Path("assets/norm/logmel_stats.npz")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--utterances", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_manifest(args.subset)
    chosen = np.random.default_rng(args.seed).choice(len(rows), args.utterances, replace=False)

    total = np.zeros(N_MELS, dtype=np.float64)
    squares = np.zeros(N_MELS, dtype=np.float64)
    frames = 0
    for count, index in enumerate(chosen, start=1):
        audio, rate = soundfile.read(f"data/librispeech/{rows[index]['audio']}", dtype="float32")
        assert rate == 16000
        mels = log_mel(audio)
        total += mels.sum(0)
        squares += (mels.astype(np.float64) ** 2).sum(0)
        frames += mels.shape[0]
        if count % 500 == 0:
            print(f"  {count}/{args.utterances} utterances, {frames:,} frames", flush=True)

    mean = total / frames
    variance = np.maximum(squares / frames - mean**2, 0.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT,
        mean=mean.astype(np.float32),
        variance=variance.astype(np.float32),
        frames=frames,
        subset=args.subset,
        utterances=args.utterances,
    )
    print(f"\n{OUT}: {frames:,} frames from {args.utterances} {args.subset} utterances")
    print(f"mean {mean.min():.2f} to {mean.max():.2f}, "
          f"std {np.sqrt(variance).min():.2f} to {np.sqrt(variance).max():.2f}")


if __name__ == "__main__":
    main()
