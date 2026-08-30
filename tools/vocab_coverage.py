"""Measures how much of the corpus a fixed whole-word vocabulary covers.

Token coverage flatters small vocabularies because the head of the Zipf
distribution is function words. The column that matters is the probability that
an entire utterance is in vocabulary, since one out-of-vocabulary content word
is usually enough to make a transcript useless.
"""

import collections
import pathlib

CORPUS = pathlib.Path("data/corpus/librispeech_domain.txt")
OUT = pathlib.Path("results/vocab_coverage.md")
SIZES = [250, 500, 1000, 2000, 3000, 5000, 8000, 10000, 20000, 50000]
UTTERANCE_WORDS = 12
ENCODER_DIM = 640


def main() -> None:
    counts = collections.Counter(CORPUS.read_text().split())
    total = sum(counts.values())

    rows, cumulative = [], 0
    ranked = counts.most_common()
    for i, (_, n) in enumerate(ranked, start=1):
        cumulative += n
        if i in SIZES:
            coverage = cumulative / total
            rows.append((i, coverage, coverage**UTTERANCE_WORDS, i * ENCODER_DIM / 1e6))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        f.write("# Whole-word vocabulary coverage\n\n")
        f.write(f"Corpus: {total:,} tokens, {len(ranked):,} distinct words.\n")
        f.write(f"Utterance length assumed {UTTERANCE_WORDS} words. ")
        f.write(f"Output layer sized at d={ENCODER_DIM}.\n\n")
        f.write("| vocab | token coverage | P(utterance fully in vocab) | output layer |\n")
        f.write("|---|---|---|---|\n")
        for size, cov, utt, params in rows:
            f.write(f"| {size:,} | {cov:.1%} | {utt:.1%} | {params:.2f}M params |\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
