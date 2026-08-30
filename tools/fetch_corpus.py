"""Builds a text corpus matching the LibriSpeech domain.

LibriSpeech is LibriVox volunteers reading public-domain Gutenberg books, so
Gutenberg prose is the same distribution the acoustic model will see. This
gives us vocabulary statistics without downloading 60GB of audio.
"""

import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from coral_speech.text import normalise_lines

# Long-form English prose, chosen only for length and public-domain status.
BOOK_IDS = [1342, 84, 2701, 1661, 98, 174, 345, 5200, 76, 2600]
MIRRORS = (
    "https://www.gutenberg.org/files/{i}/{i}-0.txt",
    "https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt",
)
OUT = pathlib.Path("data/corpus/librispeech_domain.txt")


def fetch(book_id: int) -> str:
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror.format(i=book_id), timeout=30) as r:
                return r.read().decode("utf-8", errors="ignore")
        except Exception:
            continue
    raise RuntimeError(f"every mirror failed for book {book_id}")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    words = 0
    with OUT.open("w") as out:
        for book_id in BOOK_IDS:
            for line in normalise_lines(fetch(book_id)):
                out.write(line + "\n")
                words += len(line.split())
            print(f"  fetched {book_id}", file=sys.stderr)
    print(f"wrote {OUT} ({words:,} words)")


if __name__ == "__main__":
    main()
