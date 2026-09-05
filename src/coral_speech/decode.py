"""Greedy CTC decoding and word error rate.

Decoding runs on the host. The accelerator emits logits and nothing more, which
is why GATHER and the other unsupported operations in results/op_support.md
never mattered for the decoder.
"""

import numpy as np


def collapse(ids, blank: int) -> list[int]:
    """Applies the CTC rule: drop repeats, then drop blanks."""
    out, previous = [], None
    for token in ids:
        if token != previous and token != blank:
            out.append(int(token))
        previous = token
    return out


def greedy(logits: np.ndarray, blank: int, lengths=None) -> list[list[int]]:
    """Decodes a batch of (batch, time, vocab) logits into token sequences."""
    best = logits.argmax(-1)
    if lengths is None:
        lengths = [logits.shape[1]] * logits.shape[0]
    return [collapse(row[:n], blank) for row, n in zip(best, lengths)]


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        current = [i]
        for j, hyp in enumerate(hypothesis, start=1):
            cost = 0 if ref == hyp else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def word_error_rate(references: list[str], hypotheses: list[str]) -> dict:
    """Corpus word error rate, weighted by reference length as WER is defined."""
    errors = words = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_words = reference.split()
        errors += edit_distance(ref_words, hypothesis.split())
        words += len(ref_words)
    return {"wer": errors / max(words, 1), "errors": errors, "words": words}
