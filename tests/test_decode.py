"""CTC decoding and WER tests."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.decode import collapse, edit_distance, greedy, word_error_rate

BLANK = 1023


def test_repeats_collapse_to_one_token():
    assert collapse([5, 5, 5], BLANK) == [5]


def test_a_blank_separates_a_genuine_repeat():
    assert collapse([5, BLANK, 5], BLANK) == [5, 5]


def test_blanks_are_removed():
    assert collapse([BLANK, 7, BLANK, BLANK, 8, BLANK], BLANK) == [7, 8]


def test_greedy_respects_per_utterance_lengths():
    logits = np.zeros((1, 4, 1024), dtype=np.float32)
    logits[0, :, BLANK] = 1.0
    logits[0, 0, 5] = 9.0
    logits[0, 3, 6] = 9.0
    assert greedy(logits, BLANK, lengths=[2]) == [[5]], "padding must not be decoded"


def test_edit_distance_counts_all_three_error_types():
    assert edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1      # substitution
    assert edit_distance(["a", "b"], ["a"]) == 1                     # deletion
    assert edit_distance(["a"], ["a", "b"]) == 1                     # insertion


def test_word_error_rate_weights_by_reference_length():
    """A short sentence with one error must not outweigh a long correct one."""
    result = word_error_rate(["A B", "C D E F G H I J"], ["A X", "C D E F G H I J"])
    assert result["errors"] == 1 and result["words"] == 10
    assert abs(result["wer"] - 0.1) < 1e-9


def test_perfect_transcription_is_zero():
    assert word_error_rate(["HELLO WORLD"], ["HELLO WORLD"])["wer"] == 0.0


def _lr(step, peak=1.0, warmup=100, total=1000, final=0.01):
    import importlib.util, pathlib as pl
    spec = importlib.util.spec_from_file_location(
        "trainmod", pl.Path(__file__).parent.parent / "tools" / "train.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.learning_rate(step, peak, warmup, total, final)


def test_learning_rate_warms_up_then_decays():
    assert _lr(0) == 0.0
    assert abs(_lr(100) - 1.0) < 1e-9, "peak is reached at the end of warmup"
    assert _lr(550) < _lr(100), "rate must fall after warmup"
    assert _lr(1000) < 0.02, "rate must end near the floor"
