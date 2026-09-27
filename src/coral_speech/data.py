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


def corpus_root(subset: str) -> pathlib.Path:
    """Where a subset's manifest, audio and memmaps live.

    Each corpus gets its own directory rather than being filed under
    LibriSpeech. Audio paths inside a manifest are relative to the root its
    subset resolves to. `inflect` holds speech synthesised by another model,
    used to test whether the target audio is what limits the vocoder, and
    `distil` the same teacher's tokens, durations and speech for text-to-mel.
    """
    for name in ("ljspeech", "inflect", "distil"):
        if subset.startswith(name):
            return pathlib.Path(f"data/{name}")
    return ROOT


def load_manifest(subsets: str, max_duration: float = 17.0) -> list[dict]:
    """Loads one or more comma-separated subsets into a single row list.

    Each row records which subset it came from and its position within that
    subset's manifest, so the matching feature store can be found later.
    """
    rows = []
    for subset in subsets.split(","):
        path = corpus_root(subset.strip()) / f"{subset.strip()}.jsonl"
        for position, line in enumerate(path.read_text().splitlines()):
            if line.strip():
                row = json.loads(line)
                row["index"] = position
                row["subset"] = subset.strip()
                rows.append(row)
    return [r for r in rows if r["duration"] <= max_duration]


def open_stores(subsets: str) -> dict:
    """One feature store per subset, keyed the way rows record their origin."""
    return {name.strip(): FeatureStore(name.strip()) for name in subsets.split(",")}


def features_for(row: dict) -> np.ndarray:
    audio, rate = soundfile.read(ROOT / row["audio"], dtype="float32")
    assert rate == 16000, f"{row['audio']} is {rate}Hz, expected 16000"
    return normalise_features(log_mel(audio))


class FeatureStore:
    """Precomputed log-mel features, memory mapped and sliced per utterance."""

    def __init__(self, subset: str):
        index = np.load(ROOT / f"{subset}.index.npz")
        self.offsets = index["offsets"]
        self.lengths = index["lengths"]
        self.array = np.memmap(
            ROOT / f"{subset}.features.f16",
            dtype=np.float16,
            mode="r",
            shape=(int(self.offsets[-1]), int(index["mels"])),
        )

    def __getitem__(self, row_index: int) -> np.ndarray:
        start = self.offsets[row_index]
        return np.asarray(self.array[start : start + self.lengths[row_index]], dtype=np.float32)


class AudioStore:
    """Decoded audio written by tools/precompute_audio.py, memory mapped as int16."""

    def __init__(self, subset: str):
        root = corpus_root(subset)
        index = np.load(root / f"{subset}.audio_index.npz")
        self.offsets = index["offsets"]
        self.lengths = index["lengths"]
        self.array = np.memmap(
            root / f"{subset}.audio.i16", dtype=np.int16, mode="r", shape=(int(self.offsets[-1]),)
        )

    def read(self, row_index: int, start: int, count: int) -> np.ndarray:
        """`count` samples from `start` within one utterance, as float32 in [-1, 1)."""
        assert start + count <= self.lengths[row_index], "crop runs past the end of the utterance"
        begin = self.offsets[row_index] + start
        return self.array[begin : begin + count].astype(np.float32) / 32768.0


def batches(rows, tokenizer, batch_size: int, shuffle: bool = True, seed: int = 0, stores=None):
    """Yields (features, feature_lengths, labels, label_lengths) as padded arrays."""
    ordered = sorted(rows, key=lambda r: r["duration"])
    groups = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    if shuffle:
        np.random.default_rng(seed).shuffle(groups)

    for group in groups:
        feats = [
            stores[row["subset"]][row["index"]] if stores else features_for(row)
            for row in group
        ]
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
