"""Trains the spectral vocoder: mel frames in, a spectrum per frame out.

The first version of this file supervised phase directly, with a complex L1
against the target spectrum. Phase sat at chance for 15,000 steps on two model
sizes while the loss fell (`results/m3_spectral_train.md`), because a mel
spectrogram does not determine absolute phase: shift a waveform by a fraction
of a frame and the mel is unchanged while every phase rotates. For a random
crop the target's phase is not a function of the model's input, so the term
asked for a number that cannot be predicted and the best answer is the mean,
which is incoherent.

What is learnable is self-consistency: neighbouring frames agreeing where their
windows overlap. Incoherent phase cancels under overlap-add, which changes the
magnitudes the reconstruction losses measure, so those losses do reach it. The
discriminators reach the rest. This is the recipe Vocos and HiFi-GAN use, and
neither supervises phase.

Phase error against the target is still logged, as a diagnostic. It cannot
distinguish coherent phase that differs from the original from incoherent
phase, so it is not a selector and will not approach zero on a corpus.

--quantise trains through the rounding the INT8 export does
(`coral_speech.quantize`): every convolution's weights rounded per output
channel, and every residual-stream tap rounded to 8 bits over the limits in a
.clip.json. --init-from continues a trained checkpoint's generator,
discriminator and both optimisers, with the step count at zero. --distil
then trains the rounded model to reproduce that checkpoint's float audio
instead of the recordings, with no discriminator: fine-tuning through rounding
with the GAN losses on the new corpus moved the float model 0.09 mel in 2,500
steps, faster than it closed the rounding gap.

Needs a GPU: TensorFlow has no CPU gradient for dilated convolutions.
"""

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import soundfile
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech import discriminator
from coral_speech.data import AudioStore
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import HOP_SAMPLES, N_FFT, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior
from coral_speech.quantize import fake_quant_tap, quantised_weights
from coral_speech.spectral import ALL, BINS, forward, init_weights, inverse_transform
from coral_speech.vocoder_training import (
    discriminator_loss,
    feature_matching_loss,
    generator_adversarial_loss,
    log_mel_tf,
    multi_resolution_stft_loss,
)
from train import learning_rate
from train_vocoder import CropSampler


def write_samples(directory: pathlib.Path, generated, target, count: int) -> None:
    """Writes each rendered crop beside the exact span it was scored against.

    `target` is what `reconstruct` returned, not the dev crop it came from. The
    crop still carries the leading receptive field that the generator drops, so
    writing it here offsets every pair and no comparison by ear lines up.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        soundfile.write(directory / f"{i}_generated.wav", np.asarray(generated[i]), SAMPLE_RATE)
        soundfile.write(directory / f"{i}_reference.wav", np.asarray(target[i]), SAMPLE_RATE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--subset", default="ljspeech-train")
    parser.add_argument("--dev-subset", default="ljspeech-dev")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segment-frames", type=int, default=128)
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--final-lr-fraction", type=float, default=0.05)
    parser.add_argument("--out", default="build/train_spectral")
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--eval-crops", type=int, default=16)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--results", default="results/m3_spectral_train.jsonl")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adv-weight", type=float, default=2.5)
    parser.add_argument("--fm-weight", type=float, default=2.0)
    parser.add_argument("--d-lr", type=float, default=1e-4, help="discriminator learning rate")
    parser.add_argument("--init-from", help="a trained checkpoint to fine-tune, e.g. for --quantise")
    parser.add_argument("--quantise", help="a .clip.json: train through INT8 rounding at those limits")
    parser.add_argument("--distil", action="store_true",
                        help="with --quantise, match the --init-from model's float audio, not the recordings")
    args = parser.parse_args()

    config = ALL[args.config]
    context = config.receptive_field()
    mean, variance = corpus_prior()
    prior = (tf.constant(mean), tf.constant(np.sqrt(variance)))

    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(learning_rate=args.lr)
    step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)

    d_config = discriminator.WIDE
    d_weights = to_variables(discriminator.init_weights(d_config))
    d_variables = trainable(d_weights)
    d_optimiser = tf.keras.optimizers.Adam(learning_rate=args.d_lr, beta_1=0.5, beta_2=0.9)

    checkpoint = tf.train.Checkpoint(
        weights=variables, optimiser=optimiser, step=step_counter,
        discriminator=d_variables, d_optimiser=d_optimiser,
    )
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(checkpoint, str(out / "ckpt"), max_to_keep=3)
    # Every evaluation's checkpoint is kept, because no metric here can choose
    # between them; see the comment at the evaluation below.
    picks = tf.train.CheckpointManager(checkpoint, str(out / "picks"), max_to_keep=20)
    if args.resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"resumed from {manager.latest_checkpoint} at step {int(step_counter)}", flush=True)
    elif args.init_from:
        # The optimisers come too: restarted, fresh Adam moments at 5e-5 cost
        # the float model 0.10 mel in 2,500 steps. The step is left out, so this
        # run's schedule starts at zero.
        tf.train.Checkpoint(weights=variables, discriminator=d_variables, optimiser=optimiser,
                            d_optimiser=d_optimiser).restore(
            args.init_from).expect_partial().assert_existing_objects_matched()
        print(f"fine-tuning from {args.init_from}", flush=True)

    rounded, tap = (lambda w: w), None
    if args.quantise:
        rounded, tap = quantised_weights, fake_quant_tap(json.loads(pathlib.Path(args.quantise).read_text()))
        print(f"training through INT8 rounding at the limits in {args.quantise}", flush=True)
    if args.distil:
        assert args.init_from and args.quantise, "--distil teaches the rounded model the --init-from model"
        # Loaded from the checkpoint, not copied from the student, which after a
        # restart holds the fine-tuned weights.
        teacher = to_variables(init_weights(config))
        tf.train.Checkpoint(weights=trainable(teacher)).restore(
            args.init_from).expect_partial().assert_existing_objects_matched()
        print(f"target: the float audio of {args.init_from}", flush=True)

    train = CropSampler(AudioStore(args.subset), context + args.segment_frames, seed=0)
    dev = CropSampler(AudioStore(args.dev_subset), context + args.segment_frames, seed=1234)
    dev_audio = tf.constant(dev.batch(args.eval_crops))
    print(f"{args.config}: {sum(int(np.prod(v.shape)) for v in variables) / 1e6:.2f}M params, "
          f"{context} frames of context, {len(train.rows):,} training utterances", flush=True)

    def render(audio, model_weights, model_tap):
        """Audio through a model and back, with the frames that are scored."""
        mels = (log_mel_tf(audio) - prior[0]) / prior[1]
        packed, _ = forward(config, model_weights, mels[:, None], tap=model_tap)
        generated = inverse_transform(packed)[:, 0, :, 0]
        # Frames inside the receptive field are generated from zero state, which
        # the Pi never does mid-utterance, so they are not scored.
        start = context * HOP_SAMPLES
        span = tf.minimum(tf.shape(generated)[1], tf.shape(audio)[1])
        return packed, generated[:, start:span], audio[:, start:span]

    def reconstruct(audio):
        return render(audio, rounded(weights), tap)

    def phase_error(audio, packed):
        """Diagnostic only. Coherent phase that differs from the original scores badly here."""
        target = tf.signal.stft(audio, WINDOW_SAMPLES, HOP_SAMPLES, N_FFT, pad_end=False)
        frames = tf.minimum(tf.shape(packed)[2], tf.shape(target)[1])
        predicted = tf.complex(packed[:, 0, :frames, :BINS], packed[:, 0, :frames, BINS:])
        target = target[:, :frames]
        magnitude = tf.abs(target)
        angle = tf.abs(tf.math.angle(target * tf.math.conj(predicted) + 1e-12))
        return tf.reduce_sum(angle * magnitude) / (tf.reduce_sum(magnitude) + 1e-12)

    @tf.function(input_signature=[tf.TensorSpec([args.batch_size, train.samples], tf.float32)])
    def distil_step(audio):
        _, reference, _ = render(audio, teacher, None)
        with tf.GradientTape() as tape:
            packed, generated, _ = reconstruct(audio)
            loss = multi_resolution_stft_loss(reference, generated)
        gradients, norm = tf.clip_by_global_norm(tape.gradient(loss, variables), 10.0)
        optimiser.apply_gradients(zip(gradients, variables))
        zero = tf.constant(0.0)
        return loss, loss, zero, zero, zero, phase_error(audio, packed), norm

    @tf.function(input_signature=[tf.TensorSpec([args.batch_size, train.samples], tf.float32)])
    def step(audio):
        with tf.GradientTape() as tape:
            packed, generated, target = reconstruct(audio)
            waveform = multi_resolution_stft_loss(target, generated)
            fake_logits, fake_features = discriminator.forward(d_config, d_weights, generated)
            _, real_features = discriminator.forward(d_config, d_weights, target)
            adversarial = generator_adversarial_loss(fake_logits)
            matching = feature_matching_loss(real_features, fake_features)
            loss = waveform + args.adv_weight * adversarial + args.fm_weight * matching
        gradients = tape.gradient(loss, variables)
        gradients, norm = tf.clip_by_global_norm(gradients, 10.0)
        optimiser.apply_gradients(zip(gradients, variables))

        with tf.GradientTape() as d_tape:
            real_logits, _ = discriminator.forward(d_config, d_weights, target)
            copied, _ = discriminator.forward(d_config, d_weights, tf.stop_gradient(generated))
            d_loss = discriminator_loss(real_logits, copied)
        d_optimiser.apply_gradients(zip(d_tape.gradient(d_loss, d_variables), d_variables))
        return loss, waveform, adversarial, matching, d_loss, phase_error(audio, packed), norm

    @tf.function(input_signature=[tf.TensorSpec([args.eval_crops, dev.samples], tf.float32)])
    def evaluate(audio):
        packed, generated, target = reconstruct(audio)
        waveform = multi_resolution_stft_loss(target, generated)
        mel = tf.reduce_mean(tf.abs(log_mel_tf(target) - log_mel_tf(generated)))
        return waveform, phase_error(audio, packed), mel, generated, target

    log = (out / "log.jsonl").open("a")
    started, started_at, window = time.time(), int(step_counter), []
    best = float("inf")

    while int(step_counter) < args.steps:
        current = int(step_counter) + 1
        optimiser.learning_rate.assign(
            learning_rate(current, args.lr, args.warmup, args.steps, args.final_lr_fraction)
        )
        loss, waveform, adversarial, matching, d_loss, phase, norm = (distil_step if args.distil else step)(
            tf.constant(train.batch(args.batch_size))
        )
        assert np.isfinite(float(loss)), f"loss went non-finite at step {current}"
        step_counter.assign(current)
        window.append((float(loss), float(waveform), float(adversarial), float(matching),
                       float(d_loss), float(phase)))

        if current % 50 == 0:
            values = np.mean(window, axis=0)
            rate = (current - started_at) / max(time.time() - started, 1e-9)
            record = {"step": current, "loss": round(float(values[0]), 4),
                      "waveform": round(float(values[1]), 4),
                      "adversarial": round(float(values[2]), 4),
                      "feature_matching": round(float(values[3]), 4),
                      "discriminator": round(float(values[4]), 4),
                      "phase_rad": round(float(values[5]), 4),
                      "grad_norm": round(float(norm), 2), "steps_per_s": round(rate, 2)}
            print(f"  step {current:>6}  loss {record['loss']:.4f}  wav {record['waveform']:.4f}"
                  f"  adv {record['adversarial']:.3f}  fm {record['feature_matching']:.3f}"
                  f"  d {record['discriminator']:.3f}  {rate:.1f} steps/s", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            window = []

        if current % args.save_every == 0:
            manager.save()

        if current % args.eval_every == 0:
            loss, phase, mel, generated, target = evaluate(dev_audio)
            # No metric here can pick the checkpoint. Mel distance worsens under
            # adversarial training while the audio improves, and phase error
            # cannot tell coherent phase that differs from the original apart
            # from incoherent phase. Every evaluation keeps its checkpoint
            # beside the samples written from it, and the choice is made by ear.
            best = min(best, float(mel))
            picks.save()
            record = {"step": current, "eval_loss": round(float(loss), 4),
                      "eval_phase_rad": round(float(phase), 4),
                      "eval_mel_distance": round(float(mel), 4),
                      "best_mel_distance": round(best, 4)}
            print(f"  eval  step {current}  mel {record['eval_mel_distance']:.4f}  "
                  f"phase {record['eval_phase_rad']:.4f} rad (diagnostic)", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()

            write_samples(out / "samples" / f"step_{current:07d}", generated, target,
                          min(args.samples, args.eval_crops))

    manager.save()
    summary = {"config": args.config, "subset": args.subset, "steps": int(step_counter),
               "best_mel_distance": round(best, 4)}
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
