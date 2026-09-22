"""Text normalisation for ASR transcripts."""

import re

_KEEP = re.compile(r"[A-Za-z']+")


def normalise(text: str) -> str:
    """Reduces text to the uppercase letter-and-apostrophe form ASR trains on."""
    return " ".join(_KEEP.findall(text)).upper()


def speakable(text: str) -> str:
    """Casing a phonemiser reads as words rather than as letters.

    espeak-ng treats an all-caps token as an initialism and spells it out.
    Transcripts are uppercase, so a synthesised corpus came out letter by
    letter and 3.3 times too long (`results/m3_inflect_corpus.md`).
    """
    return text.capitalize() if text.isupper() else text


def normalise_lines(text: str, min_words: int = 3):
    """Yields normalised lines, dropping fragments too short to be useful."""
    for line in text.splitlines():
        out = normalise(line)
        if len(out.split()) >= min_words:
            yield out
