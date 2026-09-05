"""Trains the BPE tokenizer used for CTC targets, on real transcripts.

The earlier tokenizer sweep in tools/train_tokenizer.py used Gutenberg prose as
a stand-in to size the vocabulary. This one trains on the actual training
transcripts, and at 1023 pieces rather than 1024 so the last output index is
free for the CTC blank.
"""

import argparse
import json
import pathlib

import sentencepiece as spm

ROOT = pathlib.Path("data/librispeech")
OUT_DIR = pathlib.Path("build/tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="train-clean-100")
    parser.add_argument("--pieces", type=int, default=1023)
    args = parser.parse_args()

    manifest = ROOT / f"{args.subset}.jsonl"
    text = OUT_DIR / f"{args.subset}.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    words = 0
    with text.open("w") as f:
        for line in manifest.read_text().splitlines():
            transcript = json.loads(line)["text"]
            f.write(transcript + "\n")
            words += len(transcript.split())

    prefix = OUT_DIR / f"librispeech{args.pieces}"
    spm.SentencePieceTrainer.train(
        input=str(text),
        model_prefix=str(prefix),
        vocab_size=args.pieces,
        model_type="bpe",
        character_coverage=1.0,
        normalization_rule_name="identity",
        bos_id=-1,
        eos_id=-1,
        minloglevel=3,
    )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    encoded = sp.encode(text.read_text())
    print(f"{prefix}.model  {sp.get_piece_size()} pieces  "
          f"{len(encoded) / words:.2f} pieces/word over {words:,} words")


if __name__ == "__main__":
    main()
