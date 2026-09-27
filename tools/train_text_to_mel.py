"""Trains the text-to-mel model on Inflect's tokens, durations and speech (ADR 0011).

Every batch is whole utterances. The model is small and runs at 100Hz, so there
is no need to crop, and whole utterances train exactly what the Pi runs: the
decoder starts from zero state and ends on `lookahead` frames of zero padding.
The encoder's output is regulated with the host's own frame plan, gathered on
the GPU, so training and the Pi cannot disagree about which frame belongs to
which phoneme.

Targets are log-mel normalised by the corpus prior, which is what the vocoder
reads. The teacher's durations drive regulation in training; the duration head
learns alongside and is used only when speaking. Every evaluation renders a few
held-out sentences through the spectral vocoder four ways: the teacher's own
audio, the teacher's mel, our mel on the teacher's durations, and our mel on
our own durations. The second separates the vocoder's errors from ours.

Needs a GPU: TensorFlow has no CPU gradient for dilated convolutions.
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
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech import spectral
from coral_speech.data import corpus_root, load_manifest
from coral_speech.encoder import to_variables, trainable
from coral_speech.frontend import SAMPLE_RATE, corpus_prior, log_mel
from coral_speech.regulate import drop_blanks, durations_from, frame_plan, regulate
from coral_speech.text_to_mel import ALL, encode, init_weights, predict
from export_spectral import load_weights as load_vocoder
from train import learning_rate


def load_corpus(subset: str, config, prior) -> list[dict]:
    """Rows with phonemes, durations and normalised mel targets, held in memory."""
    mean, std = prior
    rows, too_long = [], 0
    for row in load_manifest(subset, max_duration=1e9):
        phonemes, durations = drop_blanks(np.array(row["tokens"]), np.array(row["durations"]))
        if phonemes.size > config.max_phonemes:
            too_long += 1
            continue
        audio, rate = soundfile.read(corpus_root(subset) / row["audio"], dtype="float32")
        assert rate == SAMPLE_RATE, f"{row['audio']} is {rate}Hz"
        mels = ((log_mel(audio) - mean) / std).astype(np.float16)
        assert mels.shape[0] == durations.sum(), (
            f"{row['audio']}: {mels.shape[0]} frames of audio, durations cover {durations.sum()}"
        )
        rows.append({"phonemes": phonemes, "durations": durations, "mels": mels, "audio": row["audio"]})
    print(f"{subset}: {len(rows):,} utterances, {too_long} over {config.max_phonemes} phonemes", flush=True)
    return rows


def make_batch(rows: list[dict], config) -> dict:
    """Whole utterances, padded to the longest, with masks for what is real."""
    count, frames = len(rows), max(row["mels"].shape[0] for row in rows)
    batch = {
        "ids": np.zeros((count, config.max_phonemes), np.int32),
        "phoneme_mask": np.zeros((count, config.max_phonemes), np.float32),
        "log_durations": np.zeros((count, config.max_phonemes), np.float32),
        "frame_index": np.zeros((count, frames), np.int32),
        "position": np.zeros((count, frames), np.float32),
        "frame_mask": np.zeros((count, frames), np.float32),
        "mels": np.zeros((count, frames, config.n_mels), np.float32),
    }
    for i, row in enumerate(rows):
        phonemes, length = row["phonemes"].size, row["mels"].shape[0]
        index, position = frame_plan(row["durations"])
        batch["ids"][i, :phonemes] = row["phonemes"]
        batch["phoneme_mask"][i, :phonemes] = 1.0
        batch["log_durations"][i, :phonemes] = np.log1p(row["durations"])
        batch["frame_index"][i, :length] = index
        batch["position"][i, :length] = position
        batch["frame_mask"][i, :length] = 1.0
        batch["mels"][i, :length] = row["mels"]
    return batch


def regulated_frames(encodings, batch):
    """(batch, 1, phonemes, channels) to decoder input, zero past each utterance's end."""
    gathered = tf.gather(encodings[:, 0], batch["frame_index"], batch_dims=1)
    frames = tf.concat([gathered, tf.cast(batch["position"], gathered.dtype)[..., None]], axis=-1)
    return (frames * tf.cast(batch["frame_mask"], gathered.dtype)[..., None])[:, None]


def batches(rows: list[dict], config, batch_size: int, seed: int):
    """Endless batches of utterances of similar length, in a new order each pass."""
    ordered = sorted(range(len(rows)), key=lambda i: rows[i]["mels"].shape[0])
    groups = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng = np.random.default_rng(seed)
    while True:
        rng.shuffle(groups)
        for group in groups:
            yield make_batch([rows[i] for i in group], config)


def speak(config, weights, phonemes: np.ndarray) -> np.ndarray:
    """Phonemes to normalised log-mel the way the Pi will: our own durations, regulated on the host."""
    one_hot = np.zeros((1, 1, config.max_phonemes, config.symbols), np.float32)
    one_hot[0, 0, np.arange(phonemes.size), phonemes] = 1.0
    encodings, log_durations = encode(config, weights, tf.constant(one_hot))
    durations = durations_from(log_durations.numpy()[0, 0, : phonemes.size, 0])
    frames = regulate(encodings.numpy()[0, 0, : phonemes.size], durations)
    return predict(config, weights, tf.constant(frames[None, None])).numpy()[0, 0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(ALL), default="default")
    parser.add_argument("--subset", default="distil-train")
    parser.add_argument("--dev-subset", default="distil-dev")
    parser.add_argument("--vocoder-checkpoint", required=True, help="spectral vocoder weights, for listening")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--final-lr-fraction", type=float, default=0.05)
    parser.add_argument("--duration-weight", type=float, default=1.0)
    parser.add_argument("--out", default="build/train_text_to_mel")
    parser.add_argument("--save-every", type=int, default=2_500)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--results", default="results/m4_text_to_mel.jsonl")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = ALL[args.config]
    mean, variance = corpus_prior()
    prior = (mean, np.sqrt(variance))
    train_rows = load_corpus(args.subset, config, prior)
    dev_rows = load_corpus(args.dev_subset, config, prior)
    vocoder = load_vocoder(spectral.WIDE, args.vocoder_checkpoint)

    weights = to_variables(init_weights(config))
    variables = trainable(weights)
    optimiser = tf.keras.optimizers.Adam(learning_rate=args.lr)
    step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)
    checkpoint = tf.train.Checkpoint(weights=variables, optimiser=optimiser, step=step_counter)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(checkpoint, str(out / "ckpt"), max_to_keep=3)
    if args.resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(f"resumed from {manager.latest_checkpoint} at step {int(step_counter)}", flush=True)
    print(f"{args.config}: {sum(int(np.prod(v.shape)) for v in variables):,} parameters", flush=True)

    signature = {
        "ids": tf.TensorSpec((None, config.max_phonemes), tf.int32),
        "phoneme_mask": tf.TensorSpec((None, config.max_phonemes), tf.float32),
        "log_durations": tf.TensorSpec((None, config.max_phonemes), tf.float32),
        "frame_index": tf.TensorSpec((None, None), tf.int32),
        "position": tf.TensorSpec((None, None), tf.float32),
        "frame_mask": tf.TensorSpec((None, None), tf.float32),
        "mels": tf.TensorSpec((None, None, config.n_mels), tf.float32),
    }

    def losses(batch):
        one_hot = (tf.one_hot(batch["ids"], config.symbols) * batch["phoneme_mask"][..., None])[:, None]
        encodings, log_durations = encode(config, weights, one_hot)
        predicted = predict(config, weights, regulated_frames(encodings, batch))[:, 0]
        frame_mask = batch["frame_mask"][..., None]
        mel = tf.reduce_sum(tf.abs(predicted - batch["mels"]) * frame_mask) / (
            tf.reduce_sum(frame_mask) * config.n_mels)
        error = (log_durations[:, 0, :, 0] - batch["log_durations"]) * batch["phoneme_mask"]
        duration = tf.reduce_sum(tf.square(error)) / tf.reduce_sum(batch["phoneme_mask"])
        return mel, duration, log_durations[:, 0, :, 0]

    @tf.function(input_signature=[signature])
    def step(batch):
        with tf.GradientTape() as tape:
            mel, duration, _ = losses(batch)
            loss = mel + args.duration_weight * duration
        gradients, norm = tf.clip_by_global_norm(tape.gradient(loss, variables), 1.0)
        optimiser.apply_gradients(zip(gradients, variables))
        return loss, mel, duration, norm

    evaluate = tf.function(losses, input_signature=[signature])

    def vocode(mels: np.ndarray) -> np.ndarray:
        packed, _ = spectral.forward(spectral.WIDE, vocoder, tf.constant(mels[None, None], tf.float32))
        return spectral.inverse_transform(packed).numpy()[0, 0, :, 0]

    log = (out / "log.jsonl").open("a")
    train = batches(train_rows, config, args.batch_size, seed=0)
    started, started_at, window = time.time(), int(step_counter), []
    while int(step_counter) < args.steps:
        current = int(step_counter) + 1
        optimiser.learning_rate.assign(
            learning_rate(current, args.lr, args.warmup, args.steps, args.final_lr_fraction))
        loss, mel, duration, norm = step(next(train))
        assert np.isfinite(float(loss)), f"loss went non-finite at step {current}"
        step_counter.assign(current)
        window.append((float(loss), float(mel), float(duration)))

        if current % 50 == 0:
            values = np.mean(window, axis=0)
            rate = (current - started_at) / max(time.time() - started, 1e-9)
            record = {"step": current, "loss": round(float(values[0]), 4), "mel": round(float(values[1]), 4),
                      "duration": round(float(values[2]), 4), "grad_norm": round(float(norm), 2),
                      "steps_per_s": round(rate, 2)}
            print(f"  step {current:>6}  loss {record['loss']:.4f}  mel {record['mel']:.4f}  "
                  f"dur {record['duration']:.4f}  {rate:.1f} steps/s", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            window = []

        if current % args.save_every == 0:
            manager.save()

        if current % args.eval_every == 0:
            mels, durations, frames_off, length_off = [], [], [], []
            for start in range(0, len(dev_rows), args.batch_size):
                group = dev_rows[start : start + args.batch_size]
                mel, duration, log_durations = evaluate(make_batch(group, config))
                mels.append(float(mel))
                durations.append(float(duration))
                for row, predicted in zip(group, log_durations.numpy()):
                    guessed = durations_from(predicted[: row["phonemes"].size])
                    frames_off.append(np.abs(guessed - row["durations"]).mean())
                    length_off.append(abs(guessed.sum() - row["durations"].sum()) / row["durations"].sum())
            record = {"step": current, "eval_mel": round(float(np.mean(mels)), 4),
                      "eval_duration": round(float(np.mean(durations)), 4),
                      "eval_frames_off_per_phoneme": round(float(np.mean(frames_off)), 3),
                      "eval_length_off": round(float(np.mean(length_off)), 4)}
            print(f"  eval  step {current}  mel {record['eval_mel']:.4f}  "
                  f"{record['eval_frames_off_per_phoneme']:.2f} frames off per phoneme, "
                  f"length off {record['eval_length_off']:.1%}", flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()

            samples = out / "samples" / f"step_{current:07d}"
            samples.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(dev_rows[: args.samples]):
                teacher, _ = soundfile.read(corpus_root(args.dev_subset) / row["audio"], dtype="float32")
                batch = make_batch([row], config)
                one_hot = (tf.one_hot(batch["ids"], config.symbols) * batch["phoneme_mask"][..., None])[:, None]
                encodings, _ = encode(config, weights, one_hot)
                forced = predict(config, weights, regulated_frames(encodings, batch)).numpy()[0, 0]
                for name, audio in (("teacher", teacher),
                                    ("teacher_mel", vocode(row["mels"].astype(np.float32))),
                                    ("forced", vocode(forced)),
                                    ("spoken", vocode(speak(config, weights, row["phonemes"])))):
                    soundfile.write(samples / f"{i}_{name}.wav", audio, SAMPLE_RATE)

    manager.save()
    summary = {"config": args.config, "subset": args.subset, "steps": int(step_counter)}
    with open(args.results, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
