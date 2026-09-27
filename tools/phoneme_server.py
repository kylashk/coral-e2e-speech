"""Turns text into Inflect's phoneme ids, one JSON line in and one out, for the text-to-mel model.

The text-to-mel model was distilled on the symbols Inflect's own frontend makes
(espeak through phonemizer), so the Pi has to make the same ones. That frontend
lives in the Inflect venv beside numpy 2 and onnxruntime, which the project's Pi
venv cannot load, so this runs as its own process in the Inflect venv and
imports nothing from `coral_speech`. It loads no model, only the frontend.

Once warm it prints `{"ready": true, ...}`, then answers each `{"id", "text"}`
line on stdin with `{"id", "pieces", "dropped", "g2p_seconds"}`. Text is split
where Inflect splits it, at 280 characters, the longest the corpus holds, and
each piece is a list of symbol ids without Inflect's blanks, which is what the
model reads. espeak can emit symbols outside Inflect's set, such as a nasal
tilde; the corpus skipped those sentences, and here they are dropped and
counted. Text is phonemised verbatim, so casing is the caller's job: espeak
spells all-caps words out letter by letter (`coral_speech.text.speakable`).
"""

import argparse
import json
import os
import pathlib
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="downloaded Inflect-Micro-v2-ONNX")
    args = parser.parse_args()

    # Native code writes to file descriptor 1 directly, past sys.stdout, so fd 1
    # becomes stderr and the JSON lines go out on a private copy of it.
    protocol = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    began = time.perf_counter()
    sys.path.insert(0, str(pathlib.Path(args.model_dir) / "onnx"))
    from inference_onnx import SYMBOL_TO_ID, run_vits_frontend, split_text

    run_vits_frontend("Warming up.")
    ready = {"ready": True, "load_seconds": round(time.perf_counter() - began, 3)}
    print(json.dumps(ready), file=protocol, flush=True)

    for line in sys.stdin:
        request = json.loads(line)
        began = time.perf_counter()
        pieces, dropped = [], 0
        for text in split_text(request["text"]):
            symbols = run_vits_frontend(text).phoneme_text
            pieces.append([SYMBOL_TO_ID[s] for s in symbols if s in SYMBOL_TO_ID])
            dropped += len(symbols) - len(pieces[-1])
        print(json.dumps({
            "id": request["id"],
            "pieces": pieces,
            "dropped": dropped,
            "g2p_seconds": round(time.perf_counter() - began, 4),
        }), file=protocol, flush=True)


if __name__ == "__main__":
    main()
