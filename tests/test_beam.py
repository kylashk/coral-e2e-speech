"""Beam search tests, checked against greedy where the two must agree."""

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.beam import prefix_beam_search
from coral_speech.decode import collapse, greedy

BLANK = 4
VOCAB = 5


def confident(sequence):
    """Logits that overwhelmingly favour one symbol per frame."""
    logits = np.full((len(sequence), VOCAB), -12.0, dtype=np.float32)
    for t, token in enumerate(sequence):
        logits[t, token] = 12.0
    return logits


def test_matches_greedy_when_every_frame_is_certain():
    path = [0, 0, BLANK, 1, BLANK, BLANK, 2, 2, BLANK, 3, 3, 3]
    logits = confident(path)
    assert prefix_beam_search(logits, BLANK, beam_width=8) == collapse(path, BLANK)


def test_blank_separated_repeat_is_kept():
    path = [1, BLANK, 1]
    assert prefix_beam_search(confident(path), BLANK, beam_width=8) == [1, 1]


def test_unseparated_repeat_collapses():
    path = [1, 1, 1]
    assert prefix_beam_search(confident(path), BLANK, beam_width=8) == [1]


def test_all_blank_input_decodes_to_nothing():
    assert prefix_beam_search(confident([BLANK] * 8), BLANK, beam_width=8) == []


def test_beam_beats_greedy_when_alignments_split():
    """Two mediocre paths for one transcript should outweigh one confident rival."""
    logits = np.full((3, VOCAB), -20.0, dtype=np.float32)
    # Token 1 is spread across two alignments, token 2 sits in a single one.
    logits[0, 1], logits[0, BLANK] = math.log(0.45), math.log(0.55)
    logits[1, 1], logits[1, 2] = math.log(0.45), math.log(0.55)
    logits[2, 1], logits[2, BLANK] = math.log(0.10), math.log(0.90)
    beam = prefix_beam_search(logits, BLANK, beam_width=8)
    greedy_out = greedy(logits[None, :, :], BLANK)[0]
    assert beam == [1], f"beam gave {beam}"
    assert greedy_out != beam, "this case is meant to separate beam from greedy"
