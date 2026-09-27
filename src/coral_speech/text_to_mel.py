"""Text to mel: an encoder over the whole sentence, a decoder that streams (ADR 0011).

The encoder reads one-hot phonemes, padded to a fixed length, through
non-causal separable convolutions, and predicts each phoneme's duration. The
host repeats each encoding for its frames (`coral_speech.regulate`). The
decoder turns those frames into 64-band log-mel through causal dilated
convolutions whose history the host carries between calls, as the vocoder's is.

Each output frame is emitted `lookahead` frames late, so its prediction has
seen that far ahead. Speech anticipates: lips round for the vowel in "soon"
before the /s/ ends. The encoder already sees the whole sentence, so the delay
costs one extra decoder call before the first chunk, not a wait for input.

Separable blocks keep the model inside the SRAM that ASR segment 1 leaves; with
full kernel-5 convolutions the same shape would need about three times the
parameters.
"""

import dataclasses

import numpy as np
import tensorflow as tf

from coral_speech.encoder import trainable


@dataclasses.dataclass(frozen=True)
class TextToMelConfig:
    symbols: int = 178
    max_phonemes: int = 320
    channels: int = 192
    encoder_blocks: int = 6
    encoder_kernel: int = 5
    decoder_dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8)
    decoder_kernel: int = 5
    lookahead: int = 16
    n_mels: int = 64


def state_frames(config: TextToMelConfig) -> list[int]:
    """History each decoder block carries, in call order."""
    return [(config.decoder_kernel - 1) * dilation for dilation in config.decoder_dilations]


def zero_states(config: TextToMelConfig, batch: int = 1) -> list:
    return [tf.zeros((batch, 1, frames, config.channels)) for frames in state_frames(config)]


def init_weights(config: TextToMelConfig, seed: int = 0) -> dict:
    """He-scaled weights. Residual branches start small so each block begins near identity."""
    rng = np.random.default_rng(seed)
    channels = config.channels

    def draw(shape, fan_in, scale=1.0):
        return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in) * scale).astype(np.float32)

    def zeros(size):
        return np.zeros(size, dtype=np.float32)

    def block(kernel):
        return {
            "depthwise": draw((1, kernel, channels, 1), kernel),
            "depthwise_bias": zeros(channels),
            "expand": draw((1, 1, channels, channels), channels),
            "expand_bias": zeros(channels),
            "project": draw((1, 1, channels, channels), channels, scale=0.1),
            "project_bias": zeros(channels),
        }

    return {
        # No bias: a padding position is all zeros and should embed as zeros.
        "embedding": draw((1, 1, config.symbols, channels), 1),
        "encoder": [block(config.encoder_kernel) for _ in range(config.encoder_blocks)],
        "duration_hidden": draw((1, 1, channels, channels), channels),
        "duration_hidden_bias": zeros(channels),
        "duration": draw((1, 1, channels, 1), channels, scale=0.1),
        "duration_bias": zeros(1),
        "decoder_input": draw((1, 1, channels + 1, channels), channels + 1),
        "decoder_input_bias": zeros(channels),
        "decoder": [block(config.decoder_kernel) for _ in config.decoder_dilations],
        "output": draw((1, 1, channels, config.n_mels), channels, scale=0.1),
        "output_bias": zeros(config.n_mels),
    }


def parameter_count(config: TextToMelConfig) -> int:
    return sum(int(np.prod(np.shape(w))) for w in trainable(init_weights(config)))


def _pointwise(x, kernel, bias):
    return tf.nn.conv2d(x, kernel, strides=1, padding="VALID") + bias


def _separable(x, block, padding, dilation=1):
    """Depthwise then pointwise, a nonlinearity, then a pointwise projection."""
    h = tf.nn.depthwise_conv2d(x, block["depthwise"], strides=[1, 1, 1, 1], padding=padding,
                               dilations=[1, dilation]) + block["depthwise_bias"]
    h = tf.nn.relu(_pointwise(h, block["expand"], block["expand_bias"]))
    return _pointwise(h, block["project"], block["project_bias"])


def encode(config: TextToMelConfig, weights: dict, one_hot):
    """(batch, 1, max_phonemes, symbols) to encodings and log(1 + frames) per phoneme."""
    x = tf.nn.conv2d(one_hot, weights["embedding"], strides=1, padding="VALID")
    for block in weights["encoder"]:
        x = x + _separable(tf.nn.relu(x), block, "SAME")
    hidden = tf.nn.relu(_pointwise(tf.nn.relu(x), weights["duration_hidden"], weights["duration_hidden_bias"]))
    return x, _pointwise(hidden, weights["duration"], weights["duration_bias"])


def decode(config: TextToMelConfig, weights: dict, frames, states: list | None = None):
    """(batch, 1, frames, channels + 1) regulated frames to log-mel. Pass states to stream.

    Causal: output t depends on input up to t. `predict` shifts it to see ahead.
    """
    contexts = state_frames(config)
    if states is None:
        batch = tf.shape(frames)[0]
        states = [tf.zeros(tf.stack([batch, 1, count, config.channels])) for count in contexts]
    new_states = []

    x = _pointwise(frames, weights["decoder_input"], weights["decoder_input_bias"])
    for index, (dilation, block) in enumerate(zip(config.decoder_dilations, weights["decoder"])):
        buffered = tf.concat([states[index], tf.nn.relu(x)], axis=2)
        # From the end, so training can run utterances of any length.
        new_states.append(buffered[:, :, -contexts[index] :, :])
        x = x + _separable(buffered, block, "VALID", dilation)
    return _pointwise(tf.nn.relu(x), weights["output"], weights["output_bias"]), new_states


def predict(config: TextToMelConfig, weights: dict, frames):
    """Regulated frames to one log-mel frame each, every one having seen `lookahead` ahead.

    The input is padded with `lookahead` zero frames and the first `lookahead`
    outputs are dropped; the host streams the same way, padding at the end.
    """
    padded = tf.pad(frames, [[0, 0], [0, 0], [0, config.lookahead], [0, 0]])
    mels, _ = decode(config, weights, padded)
    return mels[:, :, config.lookahead :]


DEFAULT = TextToMelConfig()
# TINY exists so the training path can be exercised on a CPU: TensorFlow has no
# gradient for dilated convolutions there, and every dilation here is 1.
TINY = TextToMelConfig(channels=32, encoder_blocks=2, decoder_dilations=(1, 1), lookahead=4)
ALL = {"default": DEFAULT, "tiny": TINY}
