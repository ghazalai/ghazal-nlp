"""The language of a line of verse: Persian, Arabic or Turkish.

Persian poets wrote Arabic and Turkish too, whole poems and single hemistichs
inside Persian ones, and the scanner reads every line as Persian. ``line`` names
a line's language from its letter groups; ``poem`` reads the lines of one poem
together, where a line the letters leave open goes with the rest. Turkish means
Turkish in Persian script, Azerbaijani or Ottoman. This is a note beside a scan
and stops nothing: about 1 Persian line in 100 gets another language's name,
more in dialect verse.
"""

from __future__ import annotations

import gzip
import re
import struct
from functools import lru_cache
from pathlib import Path

from ._vowel_tables import PackedMap, cached
from .text import fold

DATA = Path(__file__).parent / "data"
NAMES = {"fa": "Persian", "ar": "Arabic", "tr": "Turkish"}
THRESHOLD = 6  # the log odds against Persian that name a line Arabic or Turkish
MARGIN = 10  # a line this near even odds goes with a poem that is mostly the other language
LONGEST = 5
FOLD = {ord(a): b for a, b in zip("يكىةأإٱؤ", "یکیهاااو")} | dict.fromkeys([0x640, 0x200C, 0x670, *range(0x64B, 0x653)])
GAP = re.compile("[^ء-يٱ-ۓەݐ-ݿ]+")


def _pair(raw):
    return struct.unpack("<ff", raw)


@lru_cache(maxsize=1)
def table() -> PackedMap:
    """Every letter group's log odds of Arabic and of Turkish against Persian."""
    path = DATA / "language-ngrams.tsv.gz"

    def build():
        packed = PackedMap(_pair, 8)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for row in f:
                if not row.startswith("#"):
                    gram, arabic, turkish = row.rstrip("\n").split("\t")
                    packed.add(gram, struct.pack("<ff", float(arabic), float(turkish)))
        return packed

    return cached("language", [path], build)


def odds(text: str) -> tuple[str, float]:
    """The likelier of Arabic and Turkish, and its log odds against Persian."""
    grams, arabic, turkish = table(), 0.0, 0.0
    for word in GAP.sub(" ", fold(text).translate(FOLD)).split():
        word = f"<{word}>"
        for n in range(1, LONGEST + 1):
            for i in range(len(word) - n + 1):
                if pair := grams.get(word[i:i + n]):
                    arabic += pair[0]
                    turkish += pair[1]
    return ("ar", arabic) if arabic >= turkish else ("tr", turkish)


def line(text: str) -> str:
    """``fa``, ``ar`` or ``tr`` for a line read alone."""
    language, score = odds(text)
    return language if score >= THRESHOLD else "fa"


def poem(lines: list[str]) -> list[str]:
    """Each line's language, the lines read as one poem: where at least half of
    four lines or more are Arabic, or Turkish, a line left Persian within
    ``MARGIN`` of even odds for that language goes with them."""
    scored = [odds(text) for text in lines]
    notes = [language if score >= THRESHOLD else "fa" for language, score in scored]
    for other in ("ar", "tr"):
        if len(notes) >= 4 and 2 * notes.count(other) >= len(notes):
            notes = [other if note == "fa" and language == other and score >= -MARGIN else note
                     for note, (language, score) in zip(notes, scored)]
    return notes
