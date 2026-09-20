"""Discriminator tests: the shapes it reads audio in, and the losses it drives.

The discriminator never reaches the accelerator, so nothing here checks op
support or streaming. What matters is that the period view really does fold the
waveform by period, that every sub-discriminator contributes a score, and that
the three losses are zero exactly when they should be. A loss that cannot reach
zero silently caps quality.
"""

import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.discriminator import (
    DiscriminatorConfig,
    forward,
    init_weights,
    parameter_count,
)
from coral_speech.encoder import to_variables, trainable
from coral_speech.vocoder_training import (
    discriminator_loss,
    feature_matching_loss,
    generator_adversarial_loss,
)

# Four periods and two scales at narrow widths: the real topology, test-sized.
TEST_CONFIG = DiscriminatorConfig(
    periods=(2, 3, 5), period_channels=(4, 8, 16), scales=2, scale_channels=(4, 8, 16)
)


def audio(samples: int, seed: int, batch: int = 2) -> tf.Tensor:
    rng = np.random.default_rng(seed)
    return tf.constant(rng.standard_normal((batch, samples)).astype(np.float32))


def test_initial_weights_hold_exactly_the_counted_parameters():
    weights = trainable(init_weights(TEST_CONFIG))
    assert sum(int(np.prod(w.shape)) for w in weights) == parameter_count(TEST_CONFIG)["total"]


def test_every_period_and_every_scale_returns_one_score_per_utterance():
    logits, features = forward(TEST_CONFIG, init_weights(TEST_CONFIG), audio(4000, seed=0))
    assert len(logits) == len(TEST_CONFIG.periods) + TEST_CONFIG.scales
    assert len(features) == len(logits)
    for score in logits:
        assert score.shape[0] == 2, "one row of scores per utterance in the batch"


def test_a_signal_shorter_than_a_whole_number_of_periods_is_still_scored():
    """4001 samples is not divisible by 2, 3 or 5, and must not crash or truncate a period."""
    logits, _ = forward(TEST_CONFIG, init_weights(TEST_CONFIG), audio(4001, seed=1))
    assert len(logits) == len(TEST_CONFIG.periods) + TEST_CONFIG.scales


def test_the_period_view_lays_the_waveform_out_by_period():
    """Samples one period apart must land in the same column, which is what MPD looks along."""
    from coral_speech.discriminator import period_view

    signal = tf.constant(np.arange(12, dtype=np.float32)[None])
    folded = period_view(signal, 3).numpy()[0, :, :, 0]
    np.testing.assert_array_equal(folded, np.arange(12).reshape(4, 3))


def test_a_perfect_discriminator_pays_nothing():
    real = [tf.ones((2, 1)), tf.ones((2, 1))]
    fake = [tf.zeros((2, 1)), tf.zeros((2, 1))]
    assert float(discriminator_loss(real, fake)) == 0.0


def test_a_generator_that_fools_the_discriminator_pays_nothing():
    assert float(generator_adversarial_loss([tf.ones((2, 1)), tf.ones((2, 1))])) == 0.0


def test_a_confused_discriminator_pays_the_same_for_either_mistake():
    half = [tf.fill((2, 1), 0.5)]
    called_fake_real = discriminator_loss(half, [tf.zeros((2, 1))])
    called_real_fake = discriminator_loss([tf.ones((2, 1))], half)
    assert float(called_fake_real) == float(called_real_fake) == 0.25


def test_feature_matching_is_zero_only_when_the_features_agree():
    features = [[tf.ones((2, 4, 3)), tf.zeros((2, 4, 3))]]
    assert float(feature_matching_loss(features, features)) == 0.0

    moved = [[tf.ones((2, 4, 3)) + 2.0, tf.zeros((2, 4, 3))]]
    assert float(feature_matching_loss(features, moved)) == 1.0


def test_it_scores_the_generator_the_training_loop_actually_feeds_it():
    """crop_losses hands over (batch, samples); a shape mismatch here would only show on the GPU."""
    from coral_speech.frontend import HOP_SAMPLES, WINDOW_SAMPLES
    from coral_speech.vocoder import VocoderConfig, history_frames, init_weights as init_generator
    from coral_speech.vocoder_training import crop_losses

    generator = VocoderConfig(base_channels=32)
    context = int(np.ceil(history_frames(generator)))
    segment = 16
    samples = (context + segment) * HOP_SAMPLES + WINDOW_SAMPLES - HOP_SAMPLES
    prior = (tf.zeros(64), tf.ones(64))

    _, _, _, target, generated = crop_losses(
        generator, init_generator(generator), audio(samples, seed=6), context, segment, prior
    )
    weights = init_weights(TEST_CONFIG, seed=7)
    fake_logits, fake_features = forward(TEST_CONFIG, weights, generated)
    _, real_features = forward(TEST_CONFIG, weights, target)

    assert float(generator_adversarial_loss(fake_logits)) > 0.0
    assert float(feature_matching_loss(real_features, fake_features)) > 0.0


def test_the_discriminator_learns_from_its_own_gradient():
    """Dilated convolutions have no CPU gradient; the discriminator has none, so this runs anywhere."""
    weights = to_variables(init_weights(TEST_CONFIG, seed=3))
    variables = trainable(weights)
    real, fake = audio(2000, seed=4), audio(2000, seed=5)

    with tf.GradientTape() as tape:
        real_logits, _ = forward(TEST_CONFIG, weights, real)
        fake_logits, _ = forward(TEST_CONFIG, weights, fake)
        loss = discriminator_loss(real_logits, fake_logits)
    grads = tape.gradient(loss, variables)

    assert all(g is not None for g in grads), "every discriminator weight must take gradient"
    assert max(float(tf.reduce_max(tf.abs(g))) for g in grads) > 0.0
