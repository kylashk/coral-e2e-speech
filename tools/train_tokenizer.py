"""Trains BPE tokenizers over the corpus and reports cost per vocabulary size.

Two numbers decide the vocabulary. Pieces per word sets the CTC target length,
which must stay well under the encoder frame rate. Output layer size competes
directly with encoder depth for on-chip SRAM.
"""

import pathlib

import sentencepiece as spm

CORPUS = pathlib.Path("data/corpus/librispeech_domain.txt")
MODEL_DIR = pathlib.Path("build/tokenizer")
OUT = pathlib.Path("results/tokenizer_sizes.md")
SIZES = [128, 256, 512, 1024, 2048]
ENCODER_DIM = 640


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    text = CORPUS.read_text()
    words = len(text.split())

    rows = []
    for size in SIZES:
        prefix = MODEL_DIR / f"bpe{size}"
        spm.SentencePieceTrainer.train(
            input=str(CORPUS),
            model_prefix=str(prefix),
            vocab_size=size,
            model_type="bpe",
            character_coverage=1.0,
            normalization_rule_name="identity",
            minloglevel=3,
        )
        sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
        rows.append((size, len(sp.encode(text)) / words, size * ENCODER_DIM / 1e6))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        f.write("# BPE vocabulary size against cost\n\n")
        f.write(f"Corpus: {words:,} words. Output layer sized at d={ENCODER_DIM}.\n\n")
        f.write("| vocab | pieces/word | output layer | out-of-vocabulary rate |\n")
        f.write("|---|---|---|---|\n")
        for size, pieces, params in rows:
            f.write(f"| {size} | {pieces:.2f} | {params:.2f}M params | none |\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
