"""Text normalisation for ASR transcripts."""

import re

_KEEP = re.compile(r"[A-Za-z']+")


def normalise(text: str) -> str:
    """Reduces text to the uppercase letter-and-apostrophe form ASR trains on."""
    return " ".join(_KEEP.findall(text)).upper()


def normalise_lines(text: str, min_words: int = 3):
    """Yields normalised lines, dropping fragments too short to be useful."""
    for line in text.splitlines():
        out = normalise(line)
        if len(out.split()) >= min_words:
            yield out
