"""The text-to-mel model: an encoder that sees the whole sentence, a decoder that streams.

The encoder has to see both directions, the decoder has to stream chunk by
chunk exactly as it runs as a segment, and each predicted frame has to see a
fixed number of frames ahead and no more (ADR 0011). A decoder that saw no
further than the frame it was predicting could not anticipate the next sound.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.text_to_mel import (
    DEFAULT,
    TextToMelConfig,
    decode,
    encode,
    init_weights,
    parameter_count,
    predict,
    state_frames,
    zero_states,
)

CONFIG = TextToMelConfig(symbols=10, max_phonemes=12, channels=16, encoder_blocks=2,
                         decoder_dilations=(1, 2), lookahead=4, n_mels=8)


def one_hot(ids) -> tf.Tensor:
    tokens = np.zeros((1, 1, CONFIG.max_phonemes, CONFIG.symbols), np.float32)
    tokens[0, 0, np.arange(len(ids)), ids] = 1.0
    return tf.constant(tokens)


def frames(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1, 1, count, CONFIG.channels + 1)).astype(np.float32)


def test_shapes():
    weights = init_weights(CONFIG, seed=0)
    encodings, log_durations = encode(CONFIG, weights, one_hot([1, 2, 3]))
    assert tuple(encodings.shape) == (1, 1, CONFIG.max_phonemes, CONFIG.channels)
    assert tuple(log_durations.shape) == (1, 1, CONFIG.max_phonemes, 1)
    mels, _ = decode(CONFIG, weights, tf.constant(frames(10, seed=1)))
    assert tuple(mels.shape) == (1, 1, 10, CONFIG.n_mels)


def test_the_encoder_sees_what_comes_later_in_the_sentence():
    weights = init_weights(CONFIG, seed=2)
    before, _ = encode(CONFIG, weights, one_hot([1, 2, 3, 4]))
    after, _ = encode(CONFIG, weights, one_hot([1, 2, 3, 7]))
    assert not np.allclose(before.numpy()[0, 0, 1], after.numpy()[0, 0, 1])


def test_the_decoder_streams_exactly_as_it_runs_as_a_segment():
    """The Pi runs chunks with state; training runs segments. They must agree."""
    weights = init_weights(CONFIG, seed=3)
    inputs = frames(24, seed=4)
    whole, _ = decode(CONFIG, weights, tf.constant(inputs))

    states, pieces = zero_states(CONFIG), []
    for start in range(0, 24, 8):
        piece, states = decode(CONFIG, weights, tf.constant(inputs[:, :, start : start + 8]), states)
        pieces.append(piece)
    np.testing.assert_allclose(whole.numpy(), tf.concat(pieces, axis=2).numpy(), atol=1e-5)


def test_each_frame_sees_exactly_lookahead_frames_ahead():
    weights = init_weights(CONFIG, seed=5)
    inputs = frames(20, seed=6)
    base = predict(CONFIG, weights, tf.constant(inputs)).numpy()
    assert base.shape[2] == 20, "one prediction per input frame"

    target = 6
    seen, unseen = inputs.copy(), inputs.copy()
    seen[0, 0, target + CONFIG.lookahead] += 10.0
    unseen[0, 0, target + CONFIG.lookahead + 1] += 10.0
    assert not np.allclose(predict(CONFIG, weights, tf.constant(seen)).numpy()[0, 0, target],
                           base[0, 0, target])
    np.testing.assert_allclose(predict(CONFIG, weights, tf.constant(unseen)).numpy()[0, 0, : target + 1],
                               base[0, 0, : target + 1], atol=1e-5)


def test_the_full_model_fits_beside_asr_segment_one():
    """About 1.6MiB is spare on that accelerator; parameters are one byte each in INT8."""
    assert parameter_count(DEFAULT) <= 1_500_000


def test_every_activation_stays_inside_shapes_that_compiled():
    """ADR 0009 compiled 320 by 192 to one subgraph; decoder state counts towards its window."""
    assert DEFAULT.max_phonemes * DEFAULT.channels <= 320 * 192
    widest_window = max(state_frames(DEFAULT)) + 16
    assert widest_window * (DEFAULT.channels + 1) <= 320 * 192
