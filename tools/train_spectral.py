"""Trains the spectral vocoder: mel frames in, a spectrum per frame out.

The waveform vocoder trained on magnitude losses alone and never learned phase
(`results/m3_phase.md`). This one predicts a spectrum, so phase is an output,
and the loss says so: a complex L1 against the target spectrum, which sees
phase directly, plus the multi-resolution STFT loss on the reconstructed
waveform, which sees what overlap-add does with it.

Checkpoints are selected on dev phase error, not mel distance. Mel distance
ranks two phase predictions correctly but cannot weigh phase against magnitude,
which is the comparison it lost three times.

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
from coral_speech.data import AudioStore
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import HOP_SAMPLES, N_FFT, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior
from coral_speech.spectral import ALL, BINS, forward, init_weights, inverse_transform
from coral_speech.vocoder_training import log_mel_tf, multi_resolution_stft_loss
from train import learning_rate
from train_vocoder import CropSampler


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
    args = parser.parse_args()

    config = ALL[args.config]
    context = config.receptive_field()
    mean, variance = corpus_prior()
    prior = (tf.constant(mean), tf.constant(np.sqrt(variance)))

    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(learning_rate=args.lr)
    step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)
    checkpoint = tf.train.Checkpoint(weights=variables, optimiser=optimiser, step=step_counter)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(checkpoint, str(out / "ckpt"), max_to_keep=3)
    best_manager = tf.train.CheckpointManager(checkpoint, str(out / "best"), max_to_keep=1)
    if args.resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"resumed from {manager.latest_checkpoint} at step {int(step_counter)}", flush=True)

    train = CropSampler(AudioStore(args.subset), context + args.segment_frames, seed=0)
    dev = CropSampler(AudioStore(args.dev_subset), context + args.segment_frames, seed=1234)
    dev_audio = tf.constant(dev.batch(args.eval_crops))
    print(f"{args.config}: {sum(int(np.prod(v.shape)) for v in variables) / 1e6:.2f}M params, "
          f"{context} frames of context, {len(train.rows):,} training utterances", flush=True)

    def losses(audio):
        """Complex L1 on the spectrum, and the STFT losses on what overlap-add makes of it."""
        mels = (log_mel_tf(audio) - prior[0]) / prior[1]
        packed, _ = forward(config, weights, mels[:, None])
        target = tf.signal.stft(audio, WINDOW_SAMPLES, HOP_SAMPLES, N_FFT, pad_end=False)

        frames = tf.minimum(tf.shape(packed)[2], tf.shape(target)[1])
        real = packed[:, 0, :frames, :BINS]
        imaginary = packed[:, 0, :frames, BINS:]
        target = target[:, :frames]
        # Scored on the frames past the receptive field: earlier ones are
        # generated from zero state, which the Pi never does mid-utterance.
        scored = slice(context, None)
        spectral = tf.reduce_mean(
            tf.abs(real[:, scored] - tf.math.real(target[:, scored]))
        ) + tf.reduce_mean(tf.abs(imaginary[:, scored] - tf.math.imag(target[:, scored])))

        generated = inverse_transform(packed)[:, 0, :, 0]
        start = context * HOP_SAMPLES
        span = tf.minimum(tf.shape(generated)[1], tf.shape(audio)[1])
        waveform = multi_resolution_stft_loss(audio[:, start:span], generated[:, start:span])

        magnitude = tf.abs(target[:, scored])
        angle = tf.abs(tf.math.angle(
            target[:, scored] * tf.math.conj(tf.complex(real[:, scored], imaginary[:, scored]))
            + 1e-12
        ))
        phase = tf.reduce_sum(angle * magnitude) / (tf.reduce_sum(magnitude) + 1e-12)
        return spectral + waveform, spectral, waveform, phase, generated

    @tf.function(input_signature=[tf.TensorSpec([args.batch_size, train.samples], tf.float32)])
    def step(audio):
        with tf.GradientTape() as tape:
            loss, spectral, waveform, phase, _ = losses(audio)
        gradients = tape.gradient(loss, variables)
        gradients, norm = tf.clip_by_global_norm(gradients, 10.0)
        optimiser.apply_gradients(zip(gradients, variables))
        return loss, spectral, waveform, phase, norm

    @tf.function(input_signature=[tf.TensorSpec([args.eval_crops, dev.samples], tf.float32)])
    def evaluate(audio):
        loss, spectral, waveform, phase, generated = losses(audio)
        span = tf.minimum(tf.shape(generated)[1], tf.shape(audio)[1])
        mel = tf.reduce_mean(tf.abs(
            log_mel_tf(audio[:, :span]) - log_mel_tf(generated[:, :span])
        ))
        return loss, phase, mel, generated

    log = (out / "log.jsonl").open("a")
    started, started_at, window = time.time(), int(step_counter), []
    best = float("inf")

    while int(step_counter) < args.steps:
        current = int(step_counter) + 1
        optimiser.learning_rate.assign(
            learning_rate(current, args.lr, args.warmup, args.steps, args.final_lr_fraction)
        )
        loss, spectral, waveform, phase, norm = step(tf.constant(train.batch(args.batch_size)))
        assert np.isfinite(float(loss)), f"loss went non-finite at step {current}"
        step_counter.assign(current)
        window.append((float(loss), float(spectral), float(waveform), float(phase)))

        if current % 50 == 0:
            values = np.mean(window, axis=0)
            rate = (current - started_at) / max(time.time() - started, 1e-9)
            record = {"step": current, "loss": round(float(values[0]), 4),
                      "spectral": round(float(values[1]), 4), "waveform": round(float(values[2]), 4),
                      "phase_rad": round(float(values[3]), 4),
                      "grad_norm": round(float(norm), 2), "steps_per_s": round(rate, 2)}
            print(f"  step {current:>6}  loss {record['loss']:.4f}  phase {record['phase_rad']:.3f} rad"
                  f"  grad {record['grad_norm']:.1f}  {rate:.1f} steps/s", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            window = []

        if current % args.save_every == 0:
            manager.save()

        if current % args.eval_every == 0:
            loss, phase, mel, generated = evaluate(dev_audio)
            improved = float(phase) < best - 1e-6
            if improved:
                best = float(phase)
                best_manager.save()
            record = {"step": current, "eval_loss": round(float(loss), 4),
                      "eval_phase_rad": round(float(phase), 4),
                      "eval_mel_distance": round(float(mel), 4),
                      "best_phase_rad": round(best, 4)}
            print(f"  eval  step {current}  phase {record['eval_phase_rad']:.4f} rad  "
                  f"mel {record['eval_mel_distance']:.4f}{'  best' if improved else ''}", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()

            samples = out / "samples" / f"step_{current:07d}"
            samples.mkdir(parents=True, exist_ok=True)
            for i in range(min(args.samples, args.eval_crops)):
                soundfile.write(samples / f"{i}_generated.wav", generated[i].numpy(), SAMPLE_RATE)
                soundfile.write(samples / f"{i}_reference.wav", dev_audio[i].numpy(), SAMPLE_RATE)

    manager.save()
    summary = {"config": args.config, "subset": args.subset, "steps": int(step_counter),
               "best_phase_rad": round(best, 4)}
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
