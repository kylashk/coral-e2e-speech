"""Vocoder graph tests: causality, streaming equivalence, the filterbank, the loss.

Streaming equivalence matters most. Training runs whole segments; the accelerator
runs a chunk at a time with the host carrying state. A difference between the two
would never show up in a training curve, only in what the Pi sounds like.
"""

import pathlib
import subprocess
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech import pqmf
from coral_speech.encoder import trainable
from coral_speech.synthesis import StreamingSynthesis
from coral_speech.frontend import SAMPLE_RATE, log_mel
from coral_speech.vocoder import (
    VocoderConfig,
    forward,
    init_weights,
    parameter_count,
    zero_states,
)
from coral_speech.vocoder_training import (
    crop_losses,
    expand_tf,
    log_mel_tf,
    multi_resolution_stft_loss,
)

# Widths 32, 16, 8, 4: same topology as the real model, fast enough for a test.
TEST_CONFIG = VocoderConfig(base_channels=32)


def mels(frames: int, seed: int) -> tf.Tensor:
    rng = np.random.default_rng(seed)
    return tf.constant(rng.standard_normal((1, 1, frames, 64)).astype(np.float32))


def test_initial_weights_hold_exactly_the_counted_parameters():
    weights = trainable(init_weights(TEST_CONFIG))
    assert sum(int(np.prod(w.shape)) for w in weights) == parameter_count(TEST_CONFIG)["total"]


def test_each_mel_frame_becomes_forty_samples_in_each_of_four_subbands():
    subbands, _ = forward(TEST_CONFIG, init_weights(TEST_CONFIG), mels(10, seed=0))
    assert tuple(subbands.shape) == (1, 1, 400, 4)


def test_streaming_in_chunks_matches_the_whole_segment():
    weights = init_weights(TEST_CONFIG, seed=1)
    features = mels(24, seed=2)
    whole, _ = forward(TEST_CONFIG, weights, features)

    states, pieces = zero_states(TEST_CONFIG), []
    for start in range(0, 24, 8):
        piece, states = forward(TEST_CONFIG, weights, features[:, :, start : start + 8], states)
        pieces.append(piece)
    np.testing.assert_allclose(whole.numpy(), tf.concat(pieces, axis=2).numpy(), atol=1e-5)


def test_every_point_int8_must_cover_is_offered_to_the_tap_in_order():
    names = []

    def record(x, name):
        names.append(name)
        return x

    forward(TEST_CONFIG, init_weights(TEST_CONFIG), mels(8, seed=11), tap=record)
    expected = ["prologue"]
    for stage in range(len(TEST_CONFIG.upsample)):
        expected.append(f"stage{stage}/upsample")
        for unit in range(len(TEST_CONFIG.dilations)):
            expected += [f"stage{stage}/unit{unit}/{part}" for part in ("dilated", "pointwise", "sum")]
    expected.append("epilogue")
    assert names == expected


def test_a_tap_that_changes_nothing_changes_nothing():
    weights, features = init_weights(TEST_CONFIG, seed=14), mels(16, seed=15)
    plain, _ = forward(TEST_CONFIG, weights, features)
    tapped, _ = forward(TEST_CONFIG, weights, features, tap=lambda x, name: x)
    np.testing.assert_array_equal(plain.numpy(), tapped.numpy())


def test_a_clipping_tap_bounds_the_output_and_still_streams_exactly():
    limit = 0.5

    def clip(x, name):
        return tf.clip_by_value(x, -limit, limit)

    weights, features = init_weights(TEST_CONFIG, seed=12), mels(24, seed=13)
    whole, _ = forward(TEST_CONFIG, weights, features, tap=clip)
    states, pieces = zero_states(TEST_CONFIG), []
    for start in range(0, 24, 8):
        piece, states = forward(TEST_CONFIG, weights, features[:, :, start : start + 8], states, tap=clip)
        pieces.append(piece)
    np.testing.assert_allclose(whole.numpy(), tf.concat(pieces, axis=2).numpy(), atol=1e-5)
    assert np.abs(whole.numpy()).max() <= np.tanh(limit) + 1e-6


def test_a_later_mel_frame_cannot_change_earlier_audio():
    weights = init_weights(TEST_CONFIG, seed=3)
    features = mels(20, seed=4)
    changed = features.numpy()
    changed[:, :, 12:, :] += 5.0

    original, _ = forward(TEST_CONFIG, weights, features)
    perturbed, _ = forward(TEST_CONFIG, weights, tf.constant(changed))
    np.testing.assert_allclose(original[:, :, : 12 * 40], perturbed[:, :, : 12 * 40], atol=1e-5)
    assert not np.allclose(original[:, :, 12 * 40 :], perturbed[:, :, 12 * 40 :])


def test_filterbank_analysis_then_synthesis_gives_the_audio_back():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((1, 1, SAMPLE_RATE, 1)).astype(np.float32) * 0.1
    rebuilt = pqmf.synthesis(pqmf.analysis(tf.constant(audio))).numpy()

    core = slice(200, -200)
    signal = audio[0, 0, core, 0]
    error = signal - rebuilt[0, 0, core, 0]
    snr = 10 * np.log10(np.sum(signal**2) / np.sum(error**2))
    assert snr > 30, f"reconstruction SNR {snr:.1f}dB"


def stream_synthesis(subbands: np.ndarray, history: int) -> np.ndarray:
    state, pieces = tf.zeros((1, 1, history, 4)), []
    for start in range(0, subbands.shape[2], 16):
        audio, state = pqmf.synthesis_streaming(tf.constant(subbands[:, :, start : start + 16]), state)
        pieces.append(audio.numpy()[0, 0, :, 0])
    return np.concatenate(pieces)


def test_streaming_synthesis_is_the_centred_filterbank_running_late():
    """The in-graph filterbank must be causal: same audio, TAPS // 2 samples later."""
    subbands = np.random.default_rng(8).standard_normal((1, 1, 96, 4)).astype(np.float32)
    centred = pqmf.synthesis(tf.constant(subbands)).numpy()[0, 0, :, 0]
    streamed = stream_synthesis(subbands, pqmf.HISTORY)
    delay = pqmf.TAPS // 2
    np.testing.assert_allclose(streamed[delay:], centred[:-delay], atol=1e-5)


def test_streaming_synthesis_needs_every_frame_of_its_history():
    subbands = np.random.default_rng(9).standard_normal((1, 1, 96, 4)).astype(np.float32)
    centred = pqmf.synthesis(tf.constant(subbands)).numpy()[0, 0, :, 0]
    short = stream_synthesis(subbands, pqmf.HISTORY - 1)
    delay = pqmf.TAPS // 2
    assert not np.allclose(short[delay:], centred[:-delay], atol=1e-5)


def test_numpy_synthesis_for_the_pi_matches_the_tensorflow_filterbank():
    """The Pi has no TensorFlow, so its host-side synthesis is a separate implementation."""
    subbands = np.random.default_rng(18).standard_normal((1, 1, 96, 4)).astype(np.float32)
    expected = stream_synthesis(subbands, pqmf.HISTORY)
    synthesiser = StreamingSynthesis()
    actual = np.concatenate(
        [synthesiser.push(subbands[0, 0, start : start + 16]) for start in range(0, 96, 16)]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_the_pi_host_path_loads_without_tensorflow():
    modules = "companding, data, frontend, runtime, stream, synthesis"
    code = (
        f"import sys; from coral_speech import {modules}; "
        "assert 'tensorflow' not in sys.modules, 'tensorflow was imported'"
    )
    src = str(pathlib.Path(__file__).parent.parent / "src")
    result = subprocess.run([sys.executable, "-c", code], cwd=src, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_filterbank_shapes_line_up_with_the_generator():
    audio = tf.zeros((2, 1, 1600, 1))
    subbands = pqmf.analysis(audio)
    assert tuple(subbands.shape) == (2, 1, 400, 4)
    assert tuple(pqmf.synthesis(subbands).shape) == (2, 1, 1600, 1)


def test_log_mel_on_the_gpu_matches_the_frontend_the_pi_runs():
    """The vocoder must be trained on the features the Pi computes, not a lookalike."""
    rng = np.random.default_rng(5)
    audio = rng.standard_normal(SAMPLE_RATE).astype(np.float32) * 0.1
    np.testing.assert_allclose(
        log_mel_tf(tf.constant(audio[None])).numpy()[0], log_mel(audio), rtol=1e-3, atol=1e-3
    )


def test_crop_losses_score_the_audio_that_follows_the_history():
    """Training needs a GPU for dilated gradients, so the plumbing is checked forward-only here."""
    context, segment = 29, 16
    rng = np.random.default_rng(7)
    audio = rng.standard_normal((2, (context + segment) * 160 + 240)).astype(np.float32) * 0.1
    prior = (tf.zeros(64), tf.ones(64))

    loss, full, sub, target, generated = crop_losses(
        TEST_CONFIG, init_weights(TEST_CONFIG), tf.constant(audio), context, segment, prior
    )
    scored = segment * 160 - pqmf.TAPS // 2 - 1
    assert tuple(target.shape) == tuple(generated.shape) == (2, scored)
    np.testing.assert_array_equal(target.numpy(), audio[:, context * 160 : context * 160 + scored])
    assert np.isfinite([float(loss), float(full), float(sub)]).all()


def test_a_companded_model_is_scored_after_expansion():
    """The device emits μ-law subbands; the loss has to hear what the host will play."""
    config = VocoderConfig(base_channels=32, mu=255)
    context, segment = 29, 16
    rng = np.random.default_rng(16)
    audio = tf.constant(rng.standard_normal((1, (context + segment) * 160 + 240)).astype(np.float32) * 0.1)
    weights = init_weights(config, seed=17)
    prior = (tf.zeros(64), tf.ones(64))

    *_, generated = crop_losses(config, weights, audio, context, segment, prior)
    subbands, _ = forward(config, weights, log_mel_tf(audio)[:, None])
    expected = pqmf.synthesis(expand_tf(subbands, 255))[:, 0, :, 0]
    start = context * 160
    np.testing.assert_allclose(generated.numpy(), expected[:, start : start + generated.shape[1]].numpy(), atol=1e-5)


def test_stft_loss_is_zero_for_identical_audio_and_grows_with_error():
    rng = np.random.default_rng(6)
    target = tf.constant(rng.standard_normal((2, 8000)).astype(np.float32))
    noise = tf.constant(rng.standard_normal((2, 8000)).astype(np.float32))

    same = float(multi_resolution_stft_loss(target, target))
    slight = float(multi_resolution_stft_loss(target, target + 0.05 * noise))
    heavy = float(multi_resolution_stft_loss(target, target + 0.5 * noise))
    assert same < 1e-5 < slight < heavy
