"""Piece-level n-gram language model with stupid backoff.

Scores the BPE pieces the acoustic model emits, so no lexicon or word-boundary
handling is needed. Stupid backoff rather than Kneser-Ney: it needs no
discounting maths, its scores are not normalised probabilities, and for beam
rescoring only the relative ordering matters.

Runs entirely on the host. The accelerator emits logits and nothing else.
"""

import math
import pickle

BACKOFF = 0.4


class NgramLM:
    def __init__(self, counts: dict, order: int, total: int):
        self.counts = counts
        self.order = order
        self.total = total

    @classmethod
    def load(cls, path) -> "NgramLM":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        return cls(blob["counts"], blob["order"], blob["total"])

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"counts": self.counts, "order": self.order, "total": self.total}, f, 4)

    def score(self, prefix, token: int) -> float:
        """Log score for `token` following `prefix`, backing off on unseen context."""
        context = tuple(prefix[-(self.order - 1):]) if self.order > 1 else ()
        penalty = 0.0
        while True:
            numerator = self.counts.get(context + (token,))
            if numerator:
                denominator = self.counts.get(context) if context else self.total
                if denominator:
                    return penalty + math.log(numerator / denominator)
            if not context:
                # Unseen unigram. Charge it as rarer than anything observed.
                return penalty + math.log(0.5 / self.total)
            context = context[1:]
            penalty += math.log(BACKOFF)

    def __len__(self) -> int:
        return len(self.counts)
