"""Pseudo-quadrature mirror filterbank in TensorFlow: four subbands at a quarter of the rate.

The filter design lives in synthesis.py, which the Pi can import without
TensorFlow. Analysis turns training audio into subband targets. Synthesis turns
the generator's subbands back into audio, and is a transposed convolution with
fixed taps, which is why it maps to the accelerator.

Both directions here are centred, so they add no delay and training can compare
audio sample for sample. On the device, synthesis has to be causal instead, which
delays the audio by TAPS // 2 samples, about 2ms, and changes nothing else.
"""

import tensorflow as tf

from coral_speech.synthesis import HISTORY, SUBBANDS, TAPS, filters

_ANALYSIS, _SYNTHESIS = filters()


def analysis(audio: tf.Tensor) -> tf.Tensor:
    """(batch, 1, samples, 1) audio to (batch, 1, samples / 4, 4) subbands."""
    kernel = tf.constant(_ANALYSIS.T[None, :, None, :])
    padded = tf.pad(audio, [[0, 0], [0, 0], [TAPS // 2, TAPS // 2], [0, 0]])
    return tf.nn.conv2d(padded, kernel, strides=[1, 1, SUBBANDS, 1], padding="VALID")


def synthesis(subbands: tf.Tensor) -> tf.Tensor:
    """(batch, 1, frames, 4) subbands to (batch, 1, frames * 4, 1) audio.

    Zero-stuffing followed by the synthesis filters is one transposed convolution
    with the filters reversed. Cropping TAPS // 2 samples from the front re-centres
    it; the device version keeps them, which is the delay mentioned above.
    """
    kernel = tf.constant((SUBBANDS * _SYNTHESIS[:, ::-1]).T[None, :, None, :])
    shape = tf.shape(subbands)
    length = (shape[2] - 1) * SUBBANDS + TAPS + 1
    audio = tf.nn.conv2d_transpose(
        subbands, kernel, tf.stack([shape[0], 1, length, 1]),
        strides=[1, 1, SUBBANDS, 1], padding="VALID",
    )
    return audio[:, :, TAPS // 2 : TAPS // 2 + shape[2] * SUBBANDS, :]


def synthesis_streaming(subbands: tf.Tensor, left: tf.Tensor):
    """Causal synthesis for the device, one chunk at a time.

    `left` holds the previous subband frames, HISTORY of them in practice. Every
    output sample of the current chunk is written by the current frames and at
    most HISTORY earlier ones, so prepending them and keeping only the samples the
    current frames begin makes the result exactly the centred filterbank delayed
    by TAPS // 2 samples. Returns (audio, next left).
    """
    history = left.shape[2]
    kernel = tf.constant((SUBBANDS * _SYNTHESIS[:, ::-1]).T[None, :, None, :])
    buffered = tf.concat([left, subbands], axis=2)
    shape = tf.shape(buffered)
    length = (shape[2] - 1) * SUBBANDS + TAPS + 1
    audio = tf.nn.conv2d_transpose(
        buffered, kernel, tf.stack([shape[0], 1, length, 1]),
        strides=[1, 1, SUBBANDS, 1], padding="VALID",
    )
    start = history * SUBBANDS
    return (
        audio[:, :, start : start + tf.shape(subbands)[2] * SUBBANDS, :],
        buffered[:, :, -history:, :],
    )
