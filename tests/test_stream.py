"""Real-time streaming tests.

The frame geometry is the part worth testing hard. If block boundaries shift the
windows even slightly, the encoder sees features that do not match the ones it
was trained on, and the only symptom is a worse word error rate that looks like
a modelling problem.
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, log_mel
from coral_speech.stream import FrameAssembler, LiveTranscriber, paced_blocks

CHUNK_FRAMES = 8
BLOCK_SAMPLES = CHUNK_FRAMES * HOP_SAMPLES


def waveform(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(int(SAMPLE_RATE * seconds)).astype(np.float32)


def test_assembled_frames_match_the_whole_utterance():
    audio = waveform(3.0)
    assembler = FrameAssembler(CHUNK_FRAMES)
    chunks = []
    for start in range(0, audio.size - BLOCK_SAMPLES + 1, BLOCK_SAMPLES):
        chunks += assembler.push(audio[start : start + BLOCK_SAMPLES])

    streamed = np.concatenate(chunks)
    whole = log_mel(audio)[: streamed.shape[0]]
    np.testing.assert_allclose(streamed, whole, rtol=1e-4, atol=1e-4)


def test_assembler_emits_whole_chunks_only():
    assembler = FrameAssembler(CHUNK_FRAMES)
    for chunk in assembler.push(waveform(1.0)):
        assert chunk.shape[0] == CHUNK_FRAMES


def test_assembler_holds_the_first_block_back():
    """One block of delay is the price of keeping the window overlap."""
    assembler = FrameAssembler(CHUNK_FRAMES)
    assert assembler.push(waveform(0.08)) == []
    assert len(assembler.push(waveform(0.08))) == 1


def test_block_size_does_not_change_the_frames():
    audio = waveform(2.0)
    big = FrameAssembler(CHUNK_FRAMES)
    small = FrameAssembler(CHUNK_FRAMES)

    from_big = [c for s in range(0, audio.size, BLOCK_SAMPLES * 4)
                for c in big.push(audio[s : s + BLOCK_SAMPLES * 4])]
    from_small = [c for s in range(0, audio.size, BLOCK_SAMPLES)
                  for c in small.push(audio[s : s + BLOCK_SAMPLES])]
    np.testing.assert_allclose(np.concatenate(from_big), np.concatenate(from_small))


class FakePipeline:
    """Emits a scripted token per frame, so decoding can be checked exactly."""

    def __init__(self, tokens: list[int], vocab: int):
        self.tokens = list(tokens)
        self.vocab = vocab

    def push(self, features: np.ndarray) -> np.ndarray:
        frames = features.shape[2]
        logits = np.full((1, 1, frames, self.vocab), -10.0, dtype=np.float32)
        for i in range(frames):
            logits[0, 0, i, self.tokens.pop(0)] = 10.0
        return logits


class FakeTokenizer:
    def decode(self, ids) -> str:
        return " ".join(str(i) for i in ids)


def test_greedy_collapse_spans_chunk_boundaries():
    """A repeat straddling a boundary must collapse, not emit twice."""
    blank, vocab = 3, 4
    # Token 1 ends one chunk and opens the next with no blank between them.
    tokens = [blank] * 7 + [1] + [1] + [blank] * 7
    live = LiveTranscriber(
        FakePipeline(tokens, vocab), FakeTokenizer(), CHUNK_FRAMES, blank, beam_width=0
    )
    for _ in range(3):
        live.push(waveform(0.08))
    assert live.transcript() == "1"


def test_paced_blocks_release_on_the_audio_clock():
    audio = waveform(0.4)
    start = time.perf_counter()
    blocks = list(paced_blocks(audio, BLOCK_SAMPLES))
    elapsed = time.perf_counter() - start

    assert len(blocks) == 5
    assert all(block.size == BLOCK_SAMPLES for block, _ in blocks)
    assert 0.4 <= elapsed < 0.8, f"five 80ms blocks took {elapsed:.3f}s"
