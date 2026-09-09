"""CTC prefix beam search with optional language-model shallow fusion.

Greedy decoding takes the most likely symbol per frame, which throws away the
fact that many frame alignments collapse to the same transcript. Prefix beam
search sums those alignments, so a transcript supported by several mediocre
paths can beat one supported by a single confident path.

The language model scores each newly emitted piece, weighted by `alpha`, with a
`beta` bonus per piece to offset the LM's bias toward short output. Everything
runs on the host: the accelerator only ever emits logits.
"""

import collections
import math

import numpy as np

NEG_INF = -float("inf")


def _log_sum_exp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class IncrementalBeamSearch:
    """Prefix beam search fed frame by frame, so a partial transcript exists.

    A microphone has no end, so the decoder cannot wait for one. This holds the
    beam between calls and `best()` reads the leading prefix at any point.

    `prefix_beam_search` below is this class run to completion, so there is one
    implementation rather than a live copy and a batch copy that could drift.
    """

    def __init__(
        self,
        blank: int,
        beam_width: int = 16,
        top_k: int = 8,
        lm=None,
        alpha: float = 0.0,
        beta: float = 0.0,
    ):
        self.blank = blank
        self.beam_width = beam_width
        self.top_k = top_k
        self.lm = lm
        self.alpha = alpha
        self.beta = beta
        self.reset()

    def reset(self) -> None:
        # Each prefix carries the probability that it ends in a blank and the
        # probability that it ends in its final symbol. CTC needs both to know
        # whether the next identical symbol extends the prefix or repeats it.
        self.beams = {(): (0.0, NEG_INF)}

    def push(self, logits: np.ndarray) -> None:
        """Advances over one frame of logits, or a (frames, vocab) block."""
        for frame in log_softmax(np.atleast_2d(logits).astype(np.float64)):
            self._advance(frame)

    def best(self) -> list[int]:
        """The leading prefix so far, which for a finished utterance is the answer."""
        return list(max(self.beams.items(), key=lambda item: _log_sum_exp(*item[1]))[0])

    def _advance(self, frame: np.ndarray) -> None:
        top_k, blank = self.top_k, self.blank
        candidates = np.argpartition(frame, -top_k)[-top_k:] if top_k < frame.size else range(frame.size)
        nxt = collections.defaultdict(lambda: (NEG_INF, NEG_INF))

        for prefix, (p_blank, p_symbol) in self.beams.items():
            total = _log_sum_exp(p_blank, p_symbol)
            for token in candidates:
                score = float(frame[token])

                if token == blank:
                    blank_prob, symbol_prob = nxt[prefix]
                    nxt[prefix] = (_log_sum_exp(blank_prob, total + score), symbol_prob)
                    continue

                if prefix and token == prefix[-1]:
                    # Repeating the last symbol without an intervening blank
                    # stays on the same prefix rather than emitting again.
                    blank_prob, symbol_prob = nxt[prefix]
                    nxt[prefix] = (blank_prob, _log_sum_exp(symbol_prob, p_symbol + score))
                    extended_from = p_blank
                else:
                    extended_from = total

                if extended_from == NEG_INF:
                    continue

                extension = prefix + (int(token),)
                bonus = self.alpha * self.lm.score(prefix, int(token)) + self.beta if self.lm else 0.0
                blank_prob, symbol_prob = nxt[extension]
                nxt[extension] = (
                    blank_prob,
                    _log_sum_exp(symbol_prob, extended_from + score + bonus),
                )

        self.beams = dict(
            sorted(
                nxt.items(),
                key=lambda item: _log_sum_exp(*item[1]),
                reverse=True,
            )[: self.beam_width]
        )


def prefix_beam_search(
    logits: np.ndarray,
    blank: int,
    beam_width: int = 16,
    top_k: int = 8,
    lm=None,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> list[int]:
    """Decodes one utterance's (time, vocab) logits into a token sequence."""
    search = IncrementalBeamSearch(blank, beam_width, top_k, lm, alpha, beta)
    search.push(logits)
    return search.best()


def decode_batch(logits: np.ndarray, blank: int, lengths=None, **kwargs) -> list[list[int]]:
    if lengths is None:
        lengths = [logits.shape[1]] * logits.shape[0]
    return [prefix_beam_search(row[:n], blank, **kwargs) for row, n in zip(logits, lengths)]
