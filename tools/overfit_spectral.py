"""Memorises one utterance with the spectral vocoder, to test whether phase is learnable.

The waveform vocoder's phase carries about as much information as random phase
after 235,000 steps on two corpora (`results/m3_phase.md`). Before spending
another run on the inverse-STFT head, this asks a cheaper question: can it fit
a single utterance? A model that cannot memorise one will not generalise to
thousands, and the answer costs minutes rather than hours.

The bar is measured, not guessed. 0.1 radians of magnitude-weighted phase error
costs 0.041 mel and sounds clean; 0.4 radians costs 0.194 and does not.

Phase error is weighted by the target's magnitude because the angle of a silent
bin is arbitrary and averaging it in would report noise as failure.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import soundfile
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.data import corpus_root, load_manifest
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import HOP_SAMPLES, N_FFT, SAMPLE_RATE, WINDOW_SAMPLES, corpus_prior, log_mel
from coral_speech.spectral import ALL, BINS, forward, init_weights, inverse_transform
from coral_speech.vocoder_training import multi_resolution_stft_loss


def target_spectrum(audio: tf.Tensor) -> tf.Tensor:
    return tf.signal.stft(audio, WINDOW_SAMPLES, HOP_SAMPLES, N_FFT, pad_end=False)


def phase_error(target: tf.Tensor, real: tf.Tensor, imaginary: tf.Tensor) -> tf.Tensor:
    """Mean angle between predicted and target bins, weighted by target magnitude."""
    magnitude = tf.abs(target)
    predicted = tf.complex(real, imaginary)
    # The angle between two complex numbers, via their normalised inner product.
    product = target * tf.math.conj(predicted)
    angle = tf.abs(tf.math.angle(product + 1e-12))
    return tf.reduce_sum(angle * magnitude) / (tf.reduce_sum(magnitude) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="wide")
    parser.add_argument("--subset", default="ljspeech-dev")
    parser.add_argument("--row", type=int, default=0, help="which utterance to memorise")
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--report-every", type=int, default=250)
    parser.add_argument("--out", default="build/overfit_spectral")
    parser.add_argument("--results", default="results/m3_overfit_spectral.jsonl")
    args = parser.parse_args()

    config = ALL[args.config]
    rows = load_manifest(args.subset, max_duration=1e9)
    path = corpus_root(args.subset) / rows[args.row]["audio"]
    audio, rate = soundfile.read(path, dtype="float32")
    assert rate == SAMPLE_RATE, f"{path} is {rate}Hz"
    audio = audio[: int(args.seconds * SAMPLE_RATE)]

    mean, variance = corpus_prior()
    mels = ((log_mel(audio) - mean) / np.sqrt(variance)).astype(np.float32)
    target = target_spectrum(tf.constant(audio))
    frames = min(int(mels.shape[0]), int(target.shape[0]))
    mels, target = tf.constant(mels[None, None, :frames]), target[:frames]
    reference = tf.constant(audio)

    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(learning_rate=args.lr)
    print(f"{args.config}: {sum(int(np.prod(v.shape)) for v in variables) / 1e6:.2f}M params, "
          f"{frames} frames of {path.name}", flush=True)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            packed, _ = forward(config, weights, mels)
            real, imaginary = packed[0, 0, :, :BINS], packed[0, 0, :, BINS:]
            # A complex L1 sees phase directly; the waveform loss sees what
            # overlap-add does with it, which is where the artifact is audible.
            spectral = tf.reduce_mean(tf.abs(real - tf.math.real(target))) + tf.reduce_mean(
                tf.abs(imaginary - tf.math.imag(target))
            )
            generated = inverse_transform(packed)[0, 0, :, 0]
            shared = tf.minimum(tf.size(generated), tf.size(reference))
            waveform = multi_resolution_stft_loss(
                reference[None, :shared], generated[None, :shared]
            )
            loss = spectral + waveform
        gradients = tape.gradient(loss, variables)
        gradients, norm = tf.clip_by_global_norm(gradients, 10.0)
        optimiser.apply_gradients(zip(gradients, variables))
        return loss, spectral, waveform, norm, phase_error(target, real, imaginary), generated

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record = {}
    for current in range(1, args.steps + 1):
        loss, spectral, waveform, norm, angle, generated = step()
        assert np.isfinite(float(loss)), (
            f"loss went non-finite at step {current}; training a diverged model wastes the run"
        )
        if current % args.report_every == 0 or current == 1:
            audio_out = generated.numpy()
            shared = min(audio_out.size, audio.size)
            mel = float(np.mean(np.abs(log_mel(audio[:shared]) - log_mel(audio_out[:shared]))))
            record = {
                "step": current, "loss": round(float(loss), 4),
                "spectral": round(float(spectral), 4), "waveform": round(float(waveform), 4),
                "grad_norm": round(float(norm), 2),
                "phase_error_rad": round(float(angle), 4), "mel_distance": round(mel, 4),
                "steps_per_s": round(current / (time.time() - started), 1),
            }
            print(f"  step {current:>6}  loss {record['loss']:.4f}  phase {record['phase_error_rad']:.3f} rad"
                  f"  mel {record['mel_distance']:.4f}  {record['steps_per_s']:.1f} steps/s", flush=True)

    audio_out = generated.numpy()
    soundfile.write(out / "generated.wav", audio_out, SAMPLE_RATE)
    soundfile.write(out / "reference.wav", audio, SAMPLE_RATE)
    record |= {"config": args.config, "subset": args.subset, "utterance": path.name}
    with open(args.results, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"RESULT {json.dumps(record)}")


if __name__ == "__main__":
    main()
