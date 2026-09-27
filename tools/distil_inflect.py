"""Distils text-to-mel training data from Inflect: tokens, durations and speech.

The text-to-mel model learns from a teacher rather than from recordings (ADR
0011). Inflect-Micro-v2 is VITS-style: a duration model decides how many frames
each token lasts, and a decoder speaks them. Its ONNX duration graph returns
the text encoding already expanded to frame rate, which hides any token that
lasts zero frames, so this exposes the per-token durations inside the graph as
an extra output.

For each sentence it writes a 16kHz wav and a manifest row with Inflect's token
ids and each token's duration in our 10ms frames. The teacher speaks at noise
scale 0.33 rather than 0.667, because a student trained with an L1 loss learns
the mean of its targets. Only sentences Inflect speaks in one piece are kept,
since it splices silence between pieces that no duration covers.

Runs in `.venv-teacher`, which has onnx, onnxruntime and phonemizer. On macOS
the espeakng-loader wheel carries its build machine's data path, so export
PHONEMIZER_ESPEAK_LIBRARY and ESPEAK_DATA_PATH from Homebrew's espeak-ng first.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import soundfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from coral_speech.data import corpus_root, load_manifest
from coral_speech.frontend import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES, log_mel
from coral_speech.text import normalise, speakable
from synthesise_inflect import SOURCE_RATE, resample

TEACHER_HOP_SECONDS = 256 / SOURCE_RATE
ROOT = corpus_root("distil")


def expose_durations(model: bytes) -> tuple[bytes, str]:
    """Adds a VITS duration graph's per-token durations as an extra output.

    They are the output of its one Ceil, before the cumulative sum that builds
    the alignment path. Returns the new model and the output's name.
    """
    import onnx

    proto = onnx.load_from_string(model)
    ceils = [node for node in proto.graph.node if node.op_type == "Ceil"]
    assert len(ceils) == 1, f"expected one Ceil in the duration graph, found {len(ceils)}"
    name = ceils[0].output[0]
    proto.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return proto.SerializeToString(), name


def to_our_frames(teacher: np.ndarray, frames: int) -> np.ndarray:
    """Per-token durations in Inflect's frames to ours.

    Each of our frames goes to the token whose time span holds its centre,
    half a window into the frame, because our frames are not centred.
    """
    ends = np.cumsum(teacher) * TEACHER_HOP_SECONDS
    offset = WINDOW_SAMPLES / 2 / SAMPLE_RATE
    boundaries = np.ceil((ends - offset) * SAMPLE_RATE / HOP_SAMPLES).astype(np.int64)
    assert frames <= boundaries[-1] <= frames + 2, (
        f"the teacher covers {boundaries[-1]} of our frames and the audio has {frames}"
    )
    return np.diff(np.clip(boundaries, 0, frames), prepend=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="downloaded Inflect-Micro-v2-ONNX")
    parser.add_argument("--text-subset", default="train-clean-100", help="manifest to take sentences from")
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--held-out", type=int, default=200)
    parser.add_argument("--noise-scale", type=float, default=0.33)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model_dir = pathlib.Path(args.model_dir)
    sys.path.insert(0, str(model_dir / "onnx"))
    import onnxruntime as ort
    from inference_onnx import SAMPLE_RATE as TEACHER_RATE
    from inference_onnx import SYMBOL_TO_ID, edge_fade, phonemes_to_tokens, run_vits_frontend, split_text

    assert TEACHER_RATE == SOURCE_RATE, f"Inflect speaks at {TEACHER_RATE}Hz, expected {SOURCE_RATE}"
    providers = ["CPUExecutionProvider"]
    graph, durations_name = expose_durations((model_dir / "onnx" / "duration.onnx").read_bytes())
    duration = ort.InferenceSession(graph, providers=providers)
    decode = ort.InferenceSession(str(model_dir / "onnx" / "decode.onnx"), providers=providers)

    (ROOT / "wavs").mkdir(parents=True, exist_ok=True)
    partial = ROOT / "distil.jsonl.partial"
    done = {json.loads(line)["audio"] for line in partial.read_text().splitlines()} if partial.exists() else set()
    texts = [speakable(row["text"]) for row in load_manifest(args.text_subset, max_duration=1e9)]
    texts = [text for text in texts if len(split_text(text)) == 1][: args.count]

    unspeakable = 0
    with partial.open("a") as log:
        for index, text in enumerate(texts):
            name = f"wavs/distil-{index:05d}.wav"
            if name in done:
                continue
            phonemes = run_vits_frontend(text).phoneme_text
            # espeak can emit symbols outside Inflect's set, such as a nasal
            # tilde; Inflect itself cannot tokenise those sentences either.
            if not set(phonemes) <= SYMBOL_TO_ID.keys():
                unspeakable += 1
                continue
            tokens = phonemes_to_tokens(phonemes)
            m_p, logs_p, y_mask, teacher = duration.run(
                ["m_p_exp", "logs_p_exp", "y_mask", durations_name],
                {"tokens": tokens, "lengths": np.asarray([tokens.shape[1]], dtype=np.int64),
                 "length_scale": np.asarray(1.0, dtype=np.float32)},
            )
            teacher = teacher.reshape(-1).astype(np.int64)
            assert teacher.size == tokens.shape[1], "one duration per token"
            assert teacher.sum() == m_p.shape[2], "durations must add up to the expanded frames"

            noise = np.random.default_rng(args.seed + index).standard_normal(m_p.shape, dtype=np.float32)
            waveform = decode.run(["waveform"], {
                "m_p_exp": m_p, "logs_p_exp": logs_p, "y_mask": y_mask, "zp_noise": noise,
                "noise_scale": np.asarray(args.noise_scale, dtype=np.float32),
            })[0]
            audio = np.clip(resample(edge_fade(np.asarray(waveform, dtype=np.float32).reshape(-1))), -1.0, 1.0)
            durations = to_our_frames(teacher, log_mel(audio).shape[0])

            soundfile.write(ROOT / name, audio, SAMPLE_RATE, subtype="PCM_16")
            log.write(json.dumps({
                "audio": name,
                "text": normalise(text),
                "tokens": tokens.reshape(-1).tolist(),
                "durations": durations.tolist(),
                "duration": round(audio.size / SAMPLE_RATE, 3),
                "synthetic": "Inflect-Micro-v2",
                "noise_scale": args.noise_scale,
            }) + "\n")
            log.flush()
            if (index + 1) % 250 == 0:
                print(f"  {index + 1:,}/{len(texts):,}", flush=True)

    print(f"  skipped {unspeakable} sentences with symbols Inflect lacks", flush=True)
    rows = sorted((json.loads(line) for line in partial.read_text().splitlines()), key=lambda r: r["audio"])
    for subset, subset_rows in (("distil", rows), ("distil-train", rows[: -args.held_out]),
                                ("distil-dev", rows[-args.held_out :])):
        out = ROOT / f"{subset}.jsonl"
        out.write_text("".join(json.dumps(row) + "\n" for row in subset_rows))
        seconds = sum(row["duration"] for row in subset_rows)
        print(f"  {out}: {len(subset_rows):,} utterances, {seconds / 3600:.1f} hours")


if __name__ == "__main__":
    main()
