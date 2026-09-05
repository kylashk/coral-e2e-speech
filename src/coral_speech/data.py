"""Batching for CTC training.

Utterances are sorted by duration and cut into batches of similar length, which
keeps padding low without a bucketing configuration to tune. Features are
computed on the fly; at this model size the accelerator is not the bottleneck
during training and the filterbank is cheap.
"""

import json
import pathlib

import numpy as np
import soundfile

from coral_speech.frontend import log_mel, normalise_features

ROOT = pathlib.Path("data/librispeech")


def load_manifest(subset: str, max_duration: float = 17.0) -> list[dict]:
    path = ROOT / f"{subset}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r["duration"] <= max_duration]


def features_for(row: dict) -> np.ndarray:
    audio, rate = soundfile.read(ROOT / row["audio"], dtype="float32")
    assert rate == 16000, f"{row['audio']} is {rate}Hz, expected 16000"
    return normalise_features(log_mel(audio))


def batches(rows, tokenizer, batch_size: int, shuffle: bool = True, seed: int = 0):
    """Yields (features, feature_lengths, labels, label_lengths) as padded arrays."""
    ordered = sorted(rows, key=lambda r: r["duration"])
    groups = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    if shuffle:
        np.random.default_rng(seed).shuffle(groups)

    for group in groups:
        feats = [features_for(row) for row in group]
        labels = [tokenizer.encode(row["text"]) for row in group]
        if any(len(l) == 0 for l in labels):
            continue

        max_frames = max(f.shape[0] for f in feats)
        max_labels = max(len(l) for l in labels)
        x = np.zeros((len(group), 1, max_frames, feats[0].shape[1]), dtype=np.float32)
        y = np.zeros((len(group), max_labels), dtype=np.int32)
        for i, (f, l) in enumerate(zip(feats, labels)):
            x[i, 0, : f.shape[0]] = f
            y[i, : len(l)] = l

        yield (
            x,
            np.array([f.shape[0] for f in feats], dtype=np.int32),
            y,
            np.array([len(l) for l in labels], dtype=np.int32),
        )
