"""Trains a piece-level n-gram language model on the LibriSpeech LM corpus.

The corpus is the same domain the acoustic model was trained on, public-domain
books, and is far larger than the 990k words of training transcripts. Training
the language model on the transcripts alone would mostly teach it the sentences
the acoustic model has already memorised.
"""

import argparse
import collections
import gzip
import pathlib
import sys
import urllib.request

import sentencepiece as spm

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.lm import NgramLM

URL = "https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz"
ROOT = pathlib.Path("data/lm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="assets/tokenizer/librispeech1023.model")
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--words", type=int, default=10_000_000)
    parser.add_argument("--min-count", type=int, default=2,
                        help="prune higher-order n-grams seen fewer times than this")
    parser.add_argument("--out", default="build/lm/pieces4.pkl")
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "librispeech-lm-norm.txt.gz"
    if not archive.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, archive)

    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    counts = collections.Counter()
    words = 0

    with gzip.open(archive, "rt") as f:
        batch = []
        for line in f:
            batch.append(line.strip())
            words += len(line.split())
            if len(batch) >= 20_000:
                _count(tokenizer, batch, counts, args.order)
                batch = []
                print(f"  {words:,} words, {len(counts):,} n-grams", flush=True)
            if words >= args.words:
                break
        if batch:
            _count(tokenizer, batch, counts, args.order)

    if args.min_count > 1:
        before = len(counts)
        counts = {
            gram: n for gram, n in counts.items()
            if len(gram) <= 2 or n >= args.min_count
        }
        print(f"pruned {before:,} -> {len(counts):,} n-grams")

    total = sum(n for gram, n in counts.items() if len(gram) == 1)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    NgramLM(dict(counts), args.order, total).save(out)
    print(f"{out}: order {args.order}, {len(counts):,} n-grams, "
          f"{out.stat().st_size / 1e6:.0f}MB, {words:,} words")


def _count(tokenizer, lines, counts, order) -> None:
    for pieces in tokenizer.encode(lines):
        for n in range(1, order + 1):
            for i in range(len(pieces) - n + 1):
                counts[tuple(pieces[i : i + n])] += 1


if __name__ == "__main__":
    main()
