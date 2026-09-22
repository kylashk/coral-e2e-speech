"""Speaks text with Inflect, one JSON line in and one wav out, for the audio-to-audio chain.

The chain hears speech on the Corals, turns it into text, and speaks text back
through our vocoder. Inflect-Micro-v2 on the Pi's CPU stands in for the
text-to-speech step. Its ONNX export needs onnxruntime and numpy 2, and the
project's Pi venv is on numpy 1.26 with tflite-runtime, so this runs as its own
process in its own venv and imports nothing from `coral_speech`.

Once loaded and warm it prints `{"ready": true, ...}`, then answers each
`{"id", "text"}` line on stdin with the 16kHz wav it wrote. Only those JSON
lines reach stdout. Text is spoken verbatim: all-caps words are spelled out
letter by letter, so casing is the caller's job.

The Pi browned out running Inflect on all four cores, so each session defaults
to two intra-op threads.
"""

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile
from scipy import signal

SOURCE_RATE = 24000
SAMPLE_RATE = 16000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="downloaded Inflect-Micro-v2-ONNX")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--threads", type=int, default=2, help="intra-op threads per session")
    args = parser.parse_args()

    # Native code writes to file descriptor 1 directly, past sys.stdout, so fd 1
    # becomes stderr and the JSON lines go out on a private copy of it.
    protocol = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    began = time.perf_counter()
    model_dir = pathlib.Path(args.model_dir)
    sys.path.insert(0, str(model_dir / "onnx"))
    from inference_onnx import InflectONNX

    tts = InflectONNX(model_dir, provider="cpu")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    for name in ("duration", "decode"):
        path = str(model_dir / "onnx" / f"{name}.onnx")
        setattr(tts, name, ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"]))
    tts.synthesize("Warming up.")
    ready = {"ready": True, "load_seconds": round(time.perf_counter() - began, 3)}
    print(json.dumps(ready), file=protocol, flush=True)

    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for line in sys.stdin:
        request = json.loads(line)
        path = out_dir / f"{request['id']}.wav"
        assert path.parent == out_dir, f"id must be a plain file name, got {request['id']!r}"
        began = time.perf_counter()
        rate, waveform = tts.synthesize(request["text"], speed=1.0, variation=0.667, seed=7)
        assert rate == SOURCE_RATE, f"expected {SOURCE_RATE}Hz from Inflect, got {rate}"
        audio = signal.resample_poly(waveform, 2, 3).astype(np.float32)
        spent = time.perf_counter() - began
        soundfile.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        print(json.dumps({
            "id": request["id"],
            "wav": str(path),
            "duration": round(audio.size / SAMPLE_RATE, 3),
            "synthesis_seconds": round(spent, 3),
        }), file=protocol, flush=True)


if __name__ == "__main__":
    main()
