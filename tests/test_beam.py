"""Beam search tests, checked against greedy where the two must agree."""

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.beam import IncrementalBeamSearch, prefix_beam_search
from coral_speech.decode import collapse, greedy
from coral_speech.lm import NgramLM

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


def noisy_logits(frames: int, seed: int) -> np.ndarray:
    """Logits with no clear winner, so the beam actually has to hold candidates."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((frames, VOCAB)).astype(np.float32) * 2.0


def test_incremental_decoder_matches_the_whole_utterance_one():
    """A live decoder that disagreed with the batch one would invalidate both."""
    for seed in range(5):
        logits = noisy_logits(40, seed)
        live = IncrementalBeamSearch(BLANK, beam_width=8)
        for frame in logits:
            live.push(frame)
        assert live.best() == prefix_beam_search(logits, BLANK, beam_width=8), f"seed {seed}"


def test_incremental_decoder_matches_with_language_model_fusion():
    lm = NgramLM({(1,): 6, (2,): 3, (1, 2): 4, (2, 1): 1}, order=2, total=10)
    logits = noisy_logits(40, seed=11)
    live = IncrementalBeamSearch(BLANK, beam_width=8, lm=lm, alpha=0.6, beta=3.0)
    for frame in logits:
        live.push(frame)
    assert live.best() == prefix_beam_search(
        logits, BLANK, beam_width=8, lm=lm, alpha=0.6, beta=3.0
    )


def test_incremental_decoder_is_chunk_invariant():
    logits = noisy_logits(40, seed=3)
    one_at_a_time = IncrementalBeamSearch(BLANK, beam_width=8)
    for frame in logits:
        one_at_a_time.push(frame)

    in_chunks = IncrementalBeamSearch(BLANK, beam_width=8)
    for start in range(0, 40, 8):
        in_chunks.push(logits[start : start + 8])
    assert in_chunks.best() == one_at_a_time.best()


def test_incremental_decoder_gives_a_partial_before_the_end():
    logits = confident([1, BLANK, 2, BLANK, 3])
    live = IncrementalBeamSearch(BLANK, beam_width=8)
    live.push(logits[:3])
    assert live.best() == [1, 2]
    live.push(logits[3:])
    assert live.best() == [1, 2, 3]


def test_resetting_the_incremental_decoder_forgets_the_previous_utterance():
    live = IncrementalBeamSearch(BLANK, beam_width=8)
    live.push(confident([1, BLANK, 2]))
    live.reset()
    live.push(confident([3]))
    assert live.best() == [3]
