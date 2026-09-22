"""The spectral vocoder's host side: expand the logarithm, then invert, a chunk at a time.

The accelerator emits log magnitude, cosine and sine for each frame. `exp` does
not map to the Edge TPU (ADR 0010), so the host expands and inverts. This is
numpy only, because the Pi runs tflite-runtime without TensorFlow, and it
matches `spectral.inverse_transform` sample for sample (`tests/test_istft.py`).
"""

import numpy as np

from coral_speech.frontend import HOP_SAMPLES, N_FFT, WINDOW_SAMPLES

BINS = N_FFT // 2 + 1
# The log magnitude is clamped to this range. Below the floor is silence, and
# above the ceiling no speech magnitude exists at this window length, so the
# bounds cost nothing real. They are not optional: an unbounded head feeds exp,
# which overflowed to NaN inside 250 steps the first time this trained. The
# range is also what an INT8 export has to cover, so training inside it is
# what deployment will see. MINIMUM and MAXIMUM both map to the accelerator
# (results/op_support.md).
LOG_FLOOR = -11.5
LOG_CEIL = 6.0
# `spectral.pack` maps the clamp range onto [-1, 1] for export.
LOG_CENTRE = (LOG_FLOOR + LOG_CEIL) / 2
LOG_HALF_SPAN = (LOG_CEIL - LOG_FLOOR) / 2


def synthesis_window() -> np.ndarray:
    """`tf.signal.inverse_stft_window_fn(HOP_SAMPLES)` over a periodic Hann window."""
    n = np.arange(WINDOW_SAMPLES)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * n / WINDOW_SAMPLES)
    overlaps = -(-WINDOW_SAMPLES // HOP_SAMPLES)
    squared = np.pad(window**2, (0, overlaps * HOP_SAMPLES - WINDOW_SAMPLES))
    denominator = np.tile(squared.reshape(overlaps, HOP_SAMPLES).sum(axis=0), overlaps)
    return (window / denominator[:WINDOW_SAMPLES]).astype(np.float32)


def unpack(packed: np.ndarray):
    """(frames, 3 * BINS) from the accelerator to log magnitude, cosine and sine."""
    scaled, cosine, sine = np.split(packed, 3, axis=-1)
    return scaled * LOG_HALF_SPAN + LOG_CENTRE, cosine, sine


class StreamingInverse:
    """Spectrum frames in, finished audio out, carrying the overlap between calls."""

    def __init__(self):
        self.window = synthesis_window()
        self.tail = np.zeros(WINDOW_SAMPLES - HOP_SAMPLES, dtype=np.float32)

    def push(self, log_magnitude, cosine, sine) -> np.ndarray:
        """(frames, BINS) each, to frames * HOP_SAMPLES samples.

        Cosine and sine are used as emitted, not normalised onto the unit
        circle, because training never normalised them either.
        """
        magnitude = np.exp(log_magnitude)
        frames = np.fft.irfft(magnitude * cosine + 1j * magnitude * sine, n=N_FFT, axis=1)
        frames = frames[:, :WINDOW_SAMPLES] * self.window

        count = frames.shape[0]
        audio = np.zeros((count - 1) * HOP_SAMPLES + WINDOW_SAMPLES, dtype=np.float32)
        audio[: self.tail.size] += self.tail
        for index, frame in enumerate(frames):
            audio[index * HOP_SAMPLES : index * HOP_SAMPLES + WINDOW_SAMPLES] += frame
        self.tail = audio[count * HOP_SAMPLES :]
        return audio[: count * HOP_SAMPLES]

    def flush(self) -> np.ndarray:
        """The overlap the last frame left, which no later frame will complete."""
        tail, self.tail = self.tail, np.zeros_like(self.tail)
        return tail
