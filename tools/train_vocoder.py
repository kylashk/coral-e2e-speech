"""Trains the multiband vocoder on multi-resolution STFT losses, optionally adversarial.

The first 200,000 steps ran on STFT losses alone, on the argument that
Multi-band MelGAN gets most of the way there for a multiband generator and that
a discriminator was worth its cost only if the result was audibly buzzy. It was
(`results/m3_listening.md`), so `--adversarial` adds the discriminators in
`coral_speech/discriminator.py` and warm starts from that run.

Under `--adversarial` the dev mel distance stops being the checkpoint selector.
Adversarial training usually makes it worse while the audio improves, because
the generator stops hedging towards the blurry mean, so the run keeps every
periodic checkpoint and the choice is made by listening.

Every crop carries enough mel history in front of the frames the loss is taken
on to fill the generator's receptive field. The generator is causal and starts
from zero state, so without that history every crop would open as if the
utterance had just begun, while the Pi streams mid-utterance with full history.

Inputs are log-mel normalised by the training-corpus mean and variance, a fixed
affine map that is causal and identical on the Pi.

Needs a GPU. TensorFlow's CPU kernels have no gradient for dilated convolutions,
though they run them forward, which is how the tests cover everything but the
update itself.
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
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior
from coral_speech.vocoder import ALL, history_frames, init_weights
from coral_speech.vocoder_training import (
    crop_losses,
    discriminator_loss,
    feature_matching_loss,
    generator_adversarial_loss,
    log_mel_tf,
)
from train import learning_rate


class CropSampler:
    """Random fixed-length crops, each utterance weighted by how many it can yield."""

    def __init__(self, store: AudioStore, frames: int, seed: int):
        self.store = store
        # log_mel needs a whole window for the last frame, so frames * hop samples
        # plus the window's overhang.
        self.samples = frames * HOP_SAMPLES + WINDOW_SAMPLES - HOP_SAMPLES
        self.rows = np.flatnonzero(store.lengths >= self.samples)
        room = store.lengths[self.rows] - self.samples + 1
        self.weights = room / room.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, size: int) -> np.ndarray:
        crops = np.empty((size, self.samples), dtype=np.float32)
        for i, row in enumerate(self.rng.choice(self.rows, size=size, p=self.weights)):
            start = self.rng.integers(0, self.store.lengths[row] - self.samples + 1)
            crops[i] = self.store.read(row, start, self.samples)
        return crops


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--dev-subset", default="dev-clean")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--segment-frames", type=int, default=64, help="frames the loss is taken on")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--lr", type=float, default=5e-4, help="peak learning rate")
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--final-lr-fraction", type=float, default=0.01)
    parser.add_argument("--out", default="build/train_vocoder")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-crops", type=int, default=64)
    parser.add_argument("--eval-frames", type=int, default=256)
    parser.add_argument("--samples", type=int, default=3, help="WAVs written per evaluation")
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adversarial", action="store_true", help="add the discriminators")
    parser.add_argument("--warm-start", help="generator checkpoint to start adversarial training from")
    parser.add_argument("--adv-weight", type=float, default=2.5)
    parser.add_argument("--fm-weight", type=float, default=2.0)
    parser.add_argument("--d-lr", type=float, default=1e-4, help="discriminator learning rate")
    args = parser.parse_args()

    config = ALL[args.config]
    config.check()
    context = math.ceil(history_frames(config))
    mean, variance = corpus_prior()
    prior = (tf.constant(mean), tf.constant(np.sqrt(variance)))

    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(learning_rate=args.lr)
    step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)
    parts = {"weights": variables, "optimiser": optimiser, "step": step_counter}

    d_config = discriminator.WIDE
    if args.adversarial:
        d_weights = to_variables(discriminator.init_weights(d_config))
        d_variables = trainable(d_weights)
        d_optimiser = tf.keras.optimizers.Adam(learning_rate=args.d_lr, beta_1=0.5, beta_2=0.9)
        parts |= {"discriminator": d_variables, "d_optimiser": d_optimiser}

    checkpoint = tf.train.Checkpoint(**parts)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(checkpoint, str(out / "ckpt"), max_to_keep=3)
    best_manager = tf.train.CheckpointManager(checkpoint, str(out / "best"), max_to_keep=1)
    # Adversarial runs cannot pick by dev mel distance, so each evaluation keeps
    # its own checkpoint beside the samples written from it, to choose by ear.
    picks = tf.train.CheckpointManager(checkpoint, str(out / "picks"), max_to_keep=20) if args.adversarial else None
    if args.resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"resumed from {manager.latest_checkpoint} at step {int(step_counter)}")
    elif args.warm_start:
        # The generator alone: the discriminators and both optimisers start fresh,
        # and the step counter restarts so the schedule covers this run.
        tf.train.Checkpoint(weights=variables).restore(args.warm_start).expect_partial()
        print(f"warm started the generator from {args.warm_start}")

    train = CropSampler(AudioStore(args.subset), context + args.segment_frames, seed=0)
    dev = CropSampler(AudioStore(args.dev_subset), context + args.eval_frames, seed=1234)
    dev_audio = tf.constant(dev.batch(args.eval_crops))
    params = sum(int(np.prod(v.shape)) for v in variables)
    print(f"config {args.config}: {params / 1e6:.2f}M params, {context} frames of history, "
          f"{len(train.rows):,} training utterances", flush=True)

    @tf.function(input_signature=[tf.TensorSpec([args.batch_size, train.samples], tf.float32)])
    def step(audio):
        with tf.GradientTape() as tape:
            loss, full_loss, sub_loss, _, _ = crop_losses(
                config, weights, audio, context, args.segment_frames, prior
            )
        grads = tape.gradient(loss, variables)
        grads, norm = tf.clip_by_global_norm(grads, 10.0)
        optimiser.apply_gradients(zip(grads, variables))
        return loss, full_loss, sub_loss, norm, 0.0, 0.0, 0.0

    @tf.function(input_signature=[tf.TensorSpec([args.batch_size, train.samples], tf.float32)])
    def adversarial_step(audio):
        with tf.GradientTape() as tape:
            loss, full_loss, sub_loss, target, generated = crop_losses(
                config, weights, audio, context, args.segment_frames, prior
            )
            fake_logits, fake_features = discriminator.forward(d_config, d_weights, generated)
            _, real_features = discriminator.forward(d_config, d_weights, target)
            adversarial = generator_adversarial_loss(fake_logits)
            matching = feature_matching_loss(real_features, fake_features)
            total = loss + args.adv_weight * adversarial + args.fm_weight * matching
        grads = tape.gradient(total, variables)
        grads, norm = tf.clip_by_global_norm(grads, 10.0)
        optimiser.apply_gradients(zip(grads, variables))

        with tf.GradientTape() as d_tape:
            real_logits, _ = discriminator.forward(d_config, d_weights, target)
            copied, _ = discriminator.forward(d_config, d_weights, tf.stop_gradient(generated))
            d_loss = discriminator_loss(real_logits, copied)
        d_grads = d_tape.gradient(d_loss, d_variables)
        d_optimiser.apply_gradients(zip(d_grads, d_variables))
        return loss, full_loss, sub_loss, norm, adversarial, matching, d_loss

    @tf.function
    def evaluate(audio):
        loss, full_loss, sub_loss, target, generated = crop_losses(
            config, weights, audio, context, args.eval_frames, prior
        )
        # Mean absolute log-mel difference: how far the audio's features are from
        # the features it was generated from, in the units the frontend uses.
        mel_distance = tf.reduce_mean(tf.abs(log_mel_tf(target) - log_mel_tf(generated)))
        return loss, full_loss, sub_loss, mel_distance, target, generated

    log = (out / "log.jsonl").open("a")
    # Rate counts only steps this process ran; a resumed run otherwise reports
    # every restored step as if it had taken no time.
    started, started_at, window = time.time(), int(step_counter), []
    best, since_best = float("inf"), 0

    while int(step_counter) < args.steps:
        current = int(step_counter) + 1
        optimiser.learning_rate.assign(
            learning_rate(current, args.lr, args.warmup, args.steps, args.final_lr_fraction)
        )
        run = adversarial_step if args.adversarial else step
        loss, full_loss, sub_loss, norm, adversarial, matching, d_loss = run(
            tf.constant(train.batch(args.batch_size))
        )
        step_counter.assign(current)
        window.append((float(loss), float(full_loss), float(sub_loss),
                       float(adversarial), float(matching), float(d_loss)))

        if current % 50 == 0:
            losses = np.mean(window, axis=0)
            rate = (current - started_at) / max(time.time() - started, 1e-9)
            record = {"step": current, "loss": round(float(losses[0]), 4),
                      "full": round(float(losses[1]), 4), "sub": round(float(losses[2]), 4),
                      "grad_norm": round(float(norm), 3), "steps_per_s": round(rate, 2)}
            if args.adversarial:
                record |= {"adversarial": round(float(losses[3]), 4),
                           "feature_matching": round(float(losses[4]), 4),
                           "discriminator": round(float(losses[5]), 4)}
            print(f"  step {current:>7}  loss {record['loss']:.4f}  full {record['full']:.4f}  "
                  f"sub {record['sub']:.4f}  grad {record['grad_norm']:.2f}  {rate:.2f} steps/s"
                  + (f"  adv {record['adversarial']:.4f}  fm {record['feature_matching']:.4f}"
                     f"  d {record['discriminator']:.4f}" if args.adversarial else ""),
                  flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            window = []

        if current % args.save_every == 0:
            manager.save()

        if current % args.eval_every == 0:
            loss, full_loss, sub_loss, mel_distance, target, generated = evaluate(dev_audio)
            improved = float(mel_distance) < best - 1e-6
            if improved:
                best, since_best = float(mel_distance), 0
                if not args.adversarial:
                    best_manager.save()
            else:
                since_best += 1
            if picks:
                picks.save()
            record = {"step": current, "eval_loss": round(float(loss), 4),
                      "eval_full": round(float(full_loss), 4), "eval_sub": round(float(sub_loss), 4),
                      "mel_distance": round(float(mel_distance), 4), "best_mel_distance": round(best, 4)}
            print(f"  eval  step {current}  mel distance {record['mel_distance']:.4f}  "
                  f"loss {record['eval_loss']:.4f}"
                  f"{'  best' if improved else f'  no gain for {since_best}'}", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()

            samples = out / "samples" / f"step_{current:07d}"
            samples.mkdir(parents=True, exist_ok=True)
            for i in range(args.samples):
                soundfile.write(samples / f"{i}_generated.wav", generated[i].numpy(), SAMPLE_RATE)
                soundfile.write(samples / f"{i}_reference.wav", target[i].numpy(), SAMPLE_RATE)

            if args.patience and not args.adversarial and since_best >= args.patience:
                print(f"early stop: {since_best} evaluations without improvement on {best:.4f}")
                break

    manager.save()
    print(f"done at step {int(step_counter)}, best mel distance {best:.4f} in {out / 'best'}")


if __name__ == "__main__":
    main()
