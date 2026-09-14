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
from coral_speech.companding import expand
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, log_mel
from coral_speech.stream import FrameAssembler, LiveTranscriber, LiveVocoder, paced_blocks
from coral_speech.synthesis import StreamingSynthesis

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


def test_frames_pushed_directly_give_the_same_transcript_as_audio():
    """Speech in and out share one frontend, so the transcriber must accept frames."""
    blank, vocab = 3, 4
    tokens = [blank] * 7 + [1] + [1] + [blank] * 7 + [2] * 8
    from_audio = LiveTranscriber(FakePipeline(tokens, vocab), FakeTokenizer(), CHUNK_FRAMES, blank, beam_width=0)
    from_frames = LiveTranscriber(FakePipeline(tokens, vocab), FakeTokenizer(), CHUNK_FRAMES, blank, beam_width=0)
    audio = waveform(0.32)
    assembler = FrameAssembler(CHUNK_FRAMES)
    for start in range(0, audio.size, BLOCK_SAMPLES):
        block = audio[start : start + BLOCK_SAMPLES]
        from_audio.push(block)
        for mels in assembler.push(block):
            from_frames.push_frames(mels)
    assert from_frames.transcript() == from_audio.transcript() == "1 2"


def companded_pattern(samples: int, value: float) -> np.ndarray:
    """Varying subbands; a constant would be DC, which synthesis rejects to almost nothing."""
    t = np.arange(samples)[:, None]
    return (value * np.sin(0.3 * t + np.arange(4)[None, :])).astype(np.float32)


class FakeVocoderSession:
    """Stands in for the accelerator: records what it is given, returns known companded subbands."""

    def __init__(self, value: float):
        self.value = value
        self.calls = []

    def push(self, chunk: np.ndarray) -> np.ndarray:
        self.calls.append(chunk.copy())
        return companded_pattern(chunk.shape[2] * 40, self.value)[None, None]


PRIOR = (np.full(64, -7.0, dtype=np.float32), np.full(64, 4.0, dtype=np.float32))


def log_mels(frames: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((frames, 64)).astype(np.float32)


def test_vocoder_waits_for_a_whole_chunk_before_it_speaks():
    vocoder = LiveVocoder(FakeVocoderSession(0.1), 16, 255, PRIOR)
    assert vocoder.push(log_mels(8, seed=0)).size == 0
    assert vocoder.push(log_mels(8, seed=1)).size == 16 * 160


def test_vocoder_audio_does_not_depend_on_how_frames_arrive():
    mels = log_mels(48, seed=2)
    whole_session, split_session = FakeVocoderSession(0.2), FakeVocoderSession(0.2)
    whole = LiveVocoder(whole_session, 16, 255, PRIOR).push(mels)

    split_vocoder = LiveVocoder(split_session, 16, 255, PRIOR)
    split = np.concatenate([split_vocoder.push(mels[a:b]) for a, b in ((0, 5), (5, 21), (21, 48))])
    np.testing.assert_array_equal(whole, split)
    for a, b in zip(whole_session.calls, split_session.calls):
        np.testing.assert_array_equal(a, b)


def test_vocoder_normalises_input_and_expands_output_before_synthesis():
    session = FakeVocoderSession(0.3)
    mels = log_mels(16, seed=3)
    audio = LiveVocoder(session, 16, 255, PRIOR).push(mels)

    np.testing.assert_allclose(session.calls[0][0, 0], (mels + 7.0) / 2.0, rtol=1e-6)
    expected = StreamingSynthesis().push(expand(companded_pattern(640, 0.3), 255))
    assert np.abs(expected).max() > 1e-3, "the fixture must produce audible output"
    np.testing.assert_allclose(audio, expected, atol=1e-6)


def test_paced_blocks_release_on_the_audio_clock():
    audio = waveform(0.4)
    start = time.perf_counter()
    blocks = list(paced_blocks(audio, BLOCK_SAMPLES))
    elapsed = time.perf_counter() - start

    assert len(blocks) == 5
    assert all(block.size == BLOCK_SAMPLES for block, _ in blocks)
    assert 0.4 <= elapsed < 0.8, f"five 80ms blocks took {elapsed:.3f}s"
