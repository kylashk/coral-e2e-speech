"""Running the pipeline against a clock instead of a file.

Everything measured so far fed chunks as fast as the accelerators accepted them,
which answers how fast the model can go but not whether the system keeps up with
audio arriving in real time. A source here delivers 80ms of audio every 80ms and
the transcriber has that long to finish the frontend, both accelerators and the
decoder before the next block lands.
"""

import time

import numpy as np

from coral_speech.beam import IncrementalBeamSearch
from coral_speech.companding import expand
from coral_speech.frontend import (
    HOP_SAMPLES,
    NORM_HALFLIFE_FRAMES,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    CausalNormaliser,
    log_mel,
)
from coral_speech.istft import StreamingInverse, unpack
from coral_speech.synthesis import StreamingSynthesis


class FrameAssembler:
    """Turns arriving audio into fixed-size log-mel chunks the encoder accepts.

    Running log_mel over each block alone would drop the overlap between the
    25ms window and the 10ms hop at every block boundary, so the frames would
    not match the ones the model was trained on. Holding the audio back until a
    whole chunk's worth of windows is present keeps the frame geometry identical
    to log_mel over the complete utterance, at the cost of one block of delay.
    """

    def __init__(self, chunk_frames: int):
        self.chunk_frames = chunk_frames
        self.needed = WINDOW_SAMPLES + (chunk_frames - 1) * HOP_SAMPLES
        self.advance = chunk_frames * HOP_SAMPLES
        self.buffer = np.zeros(0, dtype=np.float32)

    def push(self, block: np.ndarray) -> list[np.ndarray]:
        """Appends audio, returning whatever complete chunks it now permits."""
        self.buffer = np.concatenate([self.buffer, block])
        chunks = []
        while self.buffer.size >= self.needed:
            chunks.append(log_mel(self.buffer[: self.needed]))
            self.buffer = self.buffer[self.advance :]
        return chunks


class LiveTranscriber:
    """Frontend, encoder and decoder wired together for audio with no end.

    Every piece of state here is causal: the normaliser sees only history, the
    encoder's ring buffers carry across calls, and the beam is kept between
    chunks. Nothing waits for the utterance to finish.
    """

    def __init__(self, pipeline, tokenizer, chunk_frames: int, blank: int,
                 lm=None, beam_width: int = 16, alpha: float = 0.0, beta: float = 0.0,
                 halflife_frames: float = NORM_HALFLIFE_FRAMES, prior=None):
        self.pipeline = pipeline
        self.tokenizer = tokenizer
        self.chunk_frames = chunk_frames
        self.blank = blank
        self.assembler = FrameAssembler(chunk_frames)
        self.normaliser = CausalNormaliser(halflife_frames, prior)
        self.search = (
            IncrementalBeamSearch(blank, beam_width, lm=lm, alpha=alpha, beta=beta)
            if beam_width else None
        )
        self.greedy_ids: list[int] = []
        self.previous_token = None

    def push(self, block: np.ndarray) -> str:
        """Consumes one audio block and returns the transcript so far."""
        for mels in self.assembler.push(block):
            self.push_frames(mels)
        return self.transcript()

    def push_frames(self, mels: np.ndarray) -> None:
        """Consumes one chunk of log-mel frames, for callers sharing a frontend."""
        features = self.normaliser.push(mels)
        logits = self.pipeline.push(features.reshape(1, 1, self.chunk_frames, -1))
        frames = logits[0, 0]
        if self.search:
            self.search.push(frames)
        else:
            self._extend_greedy(frames)

    def transcript(self) -> str:
        ids = self.search.best() if self.search else self.greedy_ids
        return self.tokenizer.decode(ids)

    def _extend_greedy(self, frames: np.ndarray) -> None:
        """Collapses across the chunk boundary rather than within each chunk.

        collapse() on each chunk alone would emit a repeated symbol twice when
        the repeat straddles a boundary, because each call starts with no
        previous token.
        """
        for token in frames.argmax(-1):
            token = int(token)
            if token != self.previous_token and token != self.blank:
                self.greedy_ids.append(token)
            self.previous_token = token


class LiveVocoder:
    """Log-mel frames to audio as they arrive, one whole vocoder chunk at a time.

    Frames come from the same frontend the transcriber uses, so the vocoder
    buffers them until a chunk is complete. It normalises with the corpus prior,
    a fixed affine map, where the transcriber uses a running estimate; the two
    models were trained that way.
    """

    def __init__(self, session, chunk_frames: int, mu: int, prior):
        mean, variance = prior
        self.session = session
        self.chunk_frames = chunk_frames
        self.mu = mu
        self.mean, self.std = mean, np.sqrt(variance)
        self.pending = np.zeros((0, len(mean)), dtype=np.float32)
        self.synthesiser = StreamingSynthesis()

    def push(self, mels: np.ndarray) -> np.ndarray:
        """Appends (frames, n_mels) log-mel and returns the audio completed chunks allow.

        Audio runs TAPS // 2 samples late, the delay of causal synthesis.
        """
        self.pending = np.concatenate([self.pending, mels])
        pieces = []
        while self.pending.shape[0] >= self.chunk_frames:
            chunk = (self.pending[: self.chunk_frames] - self.mean) / self.std
            self.pending = self.pending[self.chunk_frames :]
            companded = self.session.push(chunk[None, None].astype(np.float32))[0, 0]
            pieces.append(self.synthesiser.push(expand(companded, self.mu) if self.mu else companded))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


class LiveSpectralVocoder:
    """Log-mel frames to audio through the spectral vocoder, one whole chunk at a time.

    The accelerator returns each frame's log magnitude, cosine and sine packed
    into one tensor; the host unpacks, expands and inverts them
    (`coral_speech.istft`). Normalisation is the corpus prior, as for
    LiveVocoder.
    """

    def __init__(self, session, chunk_frames: int, prior):
        mean, variance = prior
        self.session = session
        self.chunk_frames = chunk_frames
        self.mean, self.std = mean, np.sqrt(variance)
        self.pending = np.zeros((0, len(mean)), dtype=np.float32)
        self.inverse = StreamingInverse()

    def push(self, mels: np.ndarray) -> np.ndarray:
        """Appends (frames, n_mels) log-mel and returns the audio completed chunks allow."""
        self.pending = np.concatenate([self.pending, mels])
        pieces = []
        while self.pending.shape[0] >= self.chunk_frames:
            chunk = (self.pending[: self.chunk_frames] - self.mean) / self.std
            self.pending = self.pending[self.chunk_frames :]
            packed = self.session.push(chunk[None, None].astype(np.float32))[0, 0]
            pieces.append(self.inverse.push(*unpack(packed)))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def flush(self) -> np.ndarray:
        """The last frame's overlap. Frames short of a whole chunk are dropped."""
        return self.inverse.flush()


def paced_blocks(audio: np.ndarray, block_samples: int):
    """Yields blocks of a waveform on the clock a microphone would keep.

    Each block is released when a capture device would have finished recording
    it, so a consumer that cannot keep up falls behind exactly as it would on
    live input. Yields (block, lateness), where lateness is how far past its
    release time the block was actually handed over.
    """
    start = time.perf_counter()
    count = audio.size // block_samples
    for index in range(count):
        due = start + (index + 1) * block_samples / SAMPLE_RATE
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        yield audio[index * block_samples : (index + 1) * block_samples], time.perf_counter() - due
