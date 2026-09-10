"""Log-mel filterbank frontend.

Runs on the host, not the accelerator. `log` is unreachable on the Edge TPU with
this toolchain (see results/op_support.md), and the filterbank costs well under
1% of one Pi core, so moving it would buy nothing.

Frame geometry is fixed for the project: 16kHz audio, 25ms window, 10ms hop,
64 mel bins. The 10ms hop is what every stride and receptive field figure in
docs/adr is quoted against.
"""

import numpy as np

SAMPLE_RATE = 16000
WINDOW_MS = 25
HOP_MS = 10
N_MELS = 64
N_FFT = 512
FMIN, FMAX = 20.0, 7600.0

WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_MS // 1000
HOP_SAMPLES = SAMPLE_RATE * HOP_MS // 1000


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_matrix() -> np.ndarray:
    """Triangular mel filterbank, shape (N_FFT // 2 + 1, N_MELS)."""
    bins = np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2)
    centres = _mel_to_hz(bins) * N_FFT / SAMPLE_RATE
    freqs = np.arange(N_FFT // 2 + 1)[:, None]

    lower = (freqs - centres[None, :-2]) / (centres[None, 1:-1] - centres[None, :-2])
    upper = (centres[None, 2:] - freqs) / (centres[None, 2:] - centres[None, 1:-1])
    return np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)


_MEL = mel_matrix()
_HANN = np.hanning(WINDOW_SAMPLES).astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Turns a 1D waveform into (frames, N_MELS) log-mel features."""
    if audio.size < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - audio.size))

    frames = 1 + (audio.size - WINDOW_SAMPLES) // HOP_SAMPLES
    strided = np.lib.stride_tricks.as_strided(
        audio,
        shape=(frames, WINDOW_SAMPLES),
        strides=(audio.strides[0] * HOP_SAMPLES, audio.strides[0]),
    )
    spectrum = np.fft.rfft(strided * _HANN, n=N_FFT, axis=1)
    power = np.abs(spectrum).astype(np.float32) ** 2
    return np.log(power @ _MEL + 1e-6)


def normalise_features(features: np.ndarray) -> np.ndarray:
    """Per-utterance mean and variance normalisation."""
    return (features - features.mean(0, keepdims=True)) / (features.std(0, keepdims=True) + 1e-5)


NORM_HALFLIFE_FRAMES = 150
NORM_STATS = "assets/norm/logmel_stats.npz"


def corpus_prior(path: str = NORM_STATS) -> tuple[np.ndarray, np.ndarray]:
    """Loads the training-corpus mean and variance written by measure_norm_stats.py."""
    stats = np.load(path)
    return stats["mean"], stats["variance"]


class CausalNormaliser:
    """Running mean and variance per mel bin, for audio that has no end yet.

    `normalise_features` needs the whole utterance before it can normalise the
    first frame, which a microphone cannot provide. This keeps an exponential
    moving average instead, so frame t is normalised by statistics over frames
    up to t and nothing later.

    The averages are bias corrected, which is what stops the first frame from
    being divided by a variance estimated from a single sample.

    Pass `prior` to start from the corpus average rather than from nothing. It
    is entered as though it were one halflife of observation already made, so it
    decides the opening second and is outweighed by real audio soon after.
    """

    def __init__(
        self,
        halflife_frames: float = NORM_HALFLIFE_FRAMES,
        prior: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.decay = 0.5 ** (1.0 / halflife_frames)
        self.prior = prior
        self.prior_weight = halflife_frames
        self.reset()

    def reset(self) -> None:
        if self.prior is None:
            self.mean = np.zeros(N_MELS, dtype=np.float32)
            self.square = np.zeros(N_MELS, dtype=np.float32)
            self.weight = 0.0
            return
        mean, variance = self.prior
        self.mean = mean.astype(np.float32).copy()
        self.square = (variance + mean * mean).astype(np.float32)
        self.weight = self.prior_weight

    def push(self, frames: np.ndarray) -> np.ndarray:
        """Normalises (frames, N_MELS) features, carrying state across calls."""
        out = np.empty_like(frames)
        for i, frame in enumerate(frames):
            self.weight = self.weight * self.decay + 1.0
            rate = 1.0 / self.weight
            self.mean += rate * (frame - self.mean)
            self.square += rate * (frame * frame - self.square)
            variance = np.maximum(self.square - self.mean * self.mean, 0.0)
            out[i] = (frame - self.mean) / (np.sqrt(variance) + 1e-5)
        return out
