"""Training-side audio for the vocoder: log-mel on the GPU, and the STFT loss.

Nothing here runs on the Pi. log_mel_tf exists so batches are featurised on the
GPU rather than starving it from the CPU, which is what held the first ASR run to
0.52 steps/s. A test holds it to the numpy frontend the Pi actually runs.
"""

import numpy as np
import tensorflow as tf

from coral_speech import pqmf
from coral_speech.frontend import HOP_SAMPLES, N_FFT, WINDOW_SAMPLES, mel_matrix
from coral_speech.vocoder import forward

# (fft, hop, window) in samples: full band at 16kHz, subbands at 4kHz. These are
# the resolutions Multi-band MelGAN uses for its generator's STFT losses.
FULL_BAND = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240))
SUBBAND = ((384, 30, 150), (683, 60, 300), (171, 10, 60))

_MEL = tf.constant(mel_matrix())
_HANN = np.hanning(WINDOW_SAMPLES).astype(np.float32)


def expand_tf(companded: tf.Tensor, mu: int) -> tf.Tensor:
    """companding.expand inside the graph, so the loss hears what the host will play."""
    return tf.sign(companded) * tf.math.expm1(tf.abs(companded) * float(np.log1p(mu))) / mu


def log_mel_tf(audio: tf.Tensor) -> tf.Tensor:
    """(batch, samples) to (batch, frames, N_MELS), matching frontend.log_mel."""
    spectrum = tf.signal.stft(
        audio, WINDOW_SAMPLES, HOP_SAMPLES, fft_length=N_FFT,
        window_fn=lambda length, dtype: tf.constant(_HANN, dtype), pad_end=False,
    )
    power = tf.square(tf.abs(spectrum))
    return tf.math.log(tf.tensordot(power, _MEL, axes=1) + 1e-6)


def _magnitude(signal, fft: int, hop: int, window: int):
    spectrum = tf.signal.stft(
        signal, window, hop, fft_length=fft, window_fn=tf.signal.hann_window, pad_end=True
    )
    return tf.maximum(tf.abs(spectrum), 1e-7)


def multi_resolution_stft_loss(target, predicted, resolutions=FULL_BAND):
    """Spectral convergence plus log-magnitude distance, averaged over resolutions.

    Both signals are (batch, samples). Spectral convergence weights the loud
    parts; the log distance weights the quiet ones, which is where a vocoder's
    buzz and hiss live.
    """
    total = 0.0
    for fft, hop, window in resolutions:
        t = _magnitude(target, fft, hop, window)
        p = _magnitude(predicted, fft, hop, window)
        convergence = tf.norm(t - p) / tf.norm(t)
        log_distance = tf.reduce_mean(tf.abs(tf.math.log(t) - tf.math.log(p)))
        total += convergence + log_distance
    return total / len(resolutions)


def discriminator_loss(real_logits: list, fake_logits: list) -> tf.Tensor:
    """Least squares: the discriminator is asked for 1 on recordings and 0 on generations.

    Least squares rather than the log loss, following MelGAN and HiFi-GAN. It
    keeps giving the generator gradient after the discriminator starts winning,
    which is when a saturating log loss stops teaching it anything.
    """
    real = tf.add_n([tf.reduce_mean(tf.square(logit - 1.0)) for logit in real_logits])
    fake = tf.add_n([tf.reduce_mean(tf.square(logit)) for logit in fake_logits])
    return (real + fake) / len(real_logits)


def generator_adversarial_loss(fake_logits: list) -> tf.Tensor:
    """What the generator pays for being recognised: the same distance, aimed at 1."""
    return tf.add_n([tf.reduce_mean(tf.square(logit - 1.0)) for logit in fake_logits]) / len(fake_logits)


def feature_matching_loss(real_features: list, fake_features: list) -> tf.Tensor:
    """Mean absolute distance between the discriminator's own activations on each.

    The adversarial term alone says only "wrong"; this says where. It is the
    term that keeps early adversarial training from tearing up audio the STFT
    losses already had close.
    """
    layers = [
        tf.reduce_mean(tf.abs(real - fake))
        for real_stack, fake_stack in zip(real_features, fake_features)
        for real, fake in zip(real_stack, fake_stack)
    ]
    return tf.add_n(layers) / len(layers)


def crop_losses(config, weights, audio, context: int, segment: int, prior):
    """Losses on the last `segment` mel frames of each crop, `context` frames of history first.

    `audio` is (batch, samples), exactly long enough for context + segment frames.
    `prior` is the corpus (mean, std) the log-mel is normalised by. Returns the
    total loss, the full-band and subband losses, and the reference and generated
    audio trimmed to the scored window.
    """
    mean, std = prior
    per_frame = HOP_SAMPLES // config.subbands
    subbands, _ = forward(config, weights, ((log_mel_tf(audio) - mean) / std)[:, None])
    if config.mu:
        subbands = expand_tf(subbands, config.mu)

    span = (context + segment) * HOP_SAMPLES
    target = audio[:, :span]
    window = slice(context * per_frame, (context + segment) * per_frame)
    target_sub = pqmf.analysis(target[:, None, :, None])[:, :, window, :]

    def flat(s):
        return tf.reshape(tf.transpose(s, [0, 3, 1, 2]), [-1, segment * per_frame])

    sub_loss = multi_resolution_stft_loss(flat(target_sub), flat(subbands[:, :, window, :]), SUBBAND)

    # Centred synthesis looks TAPS // 2 samples ahead, which the end of the
    # generator's output cannot provide, so those samples are not scored.
    generated = pqmf.synthesis(subbands)[:, 0, :, 0]
    scored = slice(context * HOP_SAMPLES, span - pqmf.TAPS // 2 - 1)
    full_loss = multi_resolution_stft_loss(target[:, scored], generated[:, scored], FULL_BAND)
    return 0.5 * (sub_loss + full_loss), full_loss, sub_loss, target[:, scored], generated[:, scored]
