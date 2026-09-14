"""PQMF filter design and host-side synthesis, in numpy only.

The Pi runs tflite-runtime, not TensorFlow, and a μ-law vocoder has to synthesise
on the host after expanding its output. So the filterbank's design lives here,
where both the Pi and the TensorFlow code in pqmf.py can import it.

The design is the ParallelWaveGAN construction Multi-band MelGAN uses:
cosine-modulated from one Kaiser-windowed prototype, 62 taps, cutoff 0.142,
beta 9.
"""

import numpy as np

SUBBANDS = 4
TAPS = 62
CUTOFF = 0.142
BETA = 9.0
# Subband frames of history causal synthesis carries. A filter of TAPS + 1
# coefficients at stride SUBBANDS is written by 16 frames, one of them current.
HISTORY = (TAPS + SUBBANDS) // SUBBANDS - 1


def filters() -> tuple[np.ndarray, np.ndarray]:
    """Analysis and synthesis filters, each (SUBBANDS, TAPS + 1)."""
    n = np.arange(TAPS + 1) - 0.5 * TAPS
    with np.errstate(invalid="ignore", divide="ignore"):
        prototype = np.sin(np.pi * CUTOFF * n) / (np.pi * n)
    prototype[TAPS // 2] = CUTOFF
    prototype *= np.kaiser(TAPS + 1, BETA)

    def modulated(sign: float) -> np.ndarray:
        return np.stack([
            2 * prototype * np.cos(
                (2 * k + 1) * np.pi / (2 * SUBBANDS) * n + sign * (-1) ** k * np.pi / 4
            )
            for k in range(SUBBANDS)
        ]).astype(np.float32)

    return modulated(1.0), modulated(-1.0)


class StreamingSynthesis:
    """Causal synthesis a chunk at a time: pqmf.synthesis_streaming without TensorFlow.

    Zero-stuffs the subbands, convolves each band with its reversed synthesis
    filter, and keeps only the samples the current frames begin, carrying
    HISTORY frames between calls. The result is the centred filterbank running
    TAPS // 2 samples late.
    """

    def __init__(self):
        _, synthesis = filters()
        self.kernels = SUBBANDS * synthesis[:, ::-1]
        self.reset()

    def reset(self) -> None:
        self.history = np.zeros((HISTORY, SUBBANDS), dtype=np.float32)

    def push(self, frames: np.ndarray) -> np.ndarray:
        """(frames, SUBBANDS) subband samples to (frames * SUBBANDS,) audio."""
        buffered = np.concatenate([self.history, frames])
        stuffed = np.zeros((buffered.shape[0] * SUBBANDS, SUBBANDS))
        stuffed[::SUBBANDS] = buffered
        start, count = HISTORY * SUBBANDS, frames.shape[0] * SUBBANDS
        audio = sum(
            np.convolve(stuffed[:, band], self.kernels[band])[start : start + count]
            for band in range(SUBBANDS)
        )
        self.history = buffered[-HISTORY:]
        return audio.astype(np.float32)
