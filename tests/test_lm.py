"""Language model scoring tests."""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.lm import BACKOFF, NgramLM


def build() -> NgramLM:
    counts = {(1,): 10, (2,): 5, (3,): 1, (1, 2): 8, (1, 3): 2, (1, 2, 3): 6}
    return NgramLM(counts, order=3, total=16)


def test_seen_continuation_scores_higher_than_rare_one():
    lm = build()
    assert lm.score((1,), 2) > lm.score((1,), 3)


def test_full_order_context_is_used_when_present():
    lm = build()
    assert abs(lm.score((1, 2), 3) - math.log(6 / 8)) < 1e-9


def test_unseen_context_backs_off_with_a_penalty():
    lm = build()
    # Context (9,) was never seen, so this falls back to the bigram or unigram.
    assert lm.score((9,), 2) <= math.log(5 / 16) + math.log(BACKOFF) + 1e-9


def test_unseen_token_is_charged_less_than_any_observed_one():
    lm = build()
    assert lm.score((), 999) < lm.score((), 3)
