"""قافیه و ردیف: a poem's rhyme and refrain.

Which hemistichs rhyme depends on the form: in a ghazal or qasida the first
couplet's two and every second one after, in a qeta every second one, in a
masnavi each couplet's own pair, and in a robāʿī or dobeyti lines 1, 2 and 4. A
mostazad has a short piece after every hemistich or every couplet, and the pieces
rhyme among themselves as the lines before them do.
The radif is the words they all end with; the rhyme letters are the letters
before it that they share. The even hemistichs decide the rhyme, and the opening
one is checked against it, since a robāʿī's first line may not rhyme. Matching is
on letters only: harakat, ZWNJ and punctuation don't count, آ is ا, and an
ezāfe written هٔ is هی, as it's read.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, replace

from .text import fold

FORMS = ("ghazal", "qasida", "qeta", "masnavi", "robai", "dobeyti", "mostazad")
LETTERS = str.maketrans({"آ": "ا", "أ": "ا", "إ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ی", "ۀ": "هی", "ة": "ه"})
# A line may miss the rhyme the others share: one in ten, at most.
TOLERANCE = 0.1
PUNCTUATION = "،؛؟!?.,:;«»\"'()[]…-–—"


@dataclass(frozen=True, slots=True)
class Repeat:
    """A rhyme word that comes again: the two hemistichs, by index, and how many couplets later. The rule is seven or ten
    (Garakani, «ابدع البدایع», p. 254), which four classical ghazals in ten break; the opening hemistich's word at the end
    of the second couplet is ردّ القافیه, a beauty."""

    word: str
    lines: tuple[int, int]
    apart: int


@dataclass(frozen=True, slots=True)
class Rhyme:
    """``inner`` are the hemistichs that rhyme with the rest without having to: every first hemistich of a ghazal or
    qasida (تصریع), or one here and there, which in a long qasida may open it anew (تجدید مطلع)."""

    lines: tuple[int, ...]
    radif: str = ""
    qafiya: str = ""
    words: tuple[str, ...] = ()
    off: tuple[int, ...] = ()
    repeated: tuple[str, ...] = ()
    abstention: str | None = None
    again: tuple[Repeat, ...] = ()
    inner: tuple[int, ...] = ()

    @property
    def rawi(self) -> str:
        """The last rhyme letter: the rawi, unless the rhyme ends in a suffix (دل‌ها)."""
        return self.qafiya[-1:]

    @property
    def letters(self) -> str:
        """The rhyme letters and the radif without spaces, as Ganjoor writes them."""
        return self.qafiya + key(self.radif.replace(" ", ""))


def key(word: str) -> str:
    word = fold(word).replace("هٔ", "هی").translate(LETTERS)
    return "".join(c for c in word if unicodedata.category(c).startswith("L"))


def words(line: str) -> list[tuple[str, str]]:
    """(as written, letters) for each word of ``line``."""
    return [(w.strip(PUNCTUATION), k) for w in fold(line).split() if (k := key(w))]


def groups(count: int, form: str, couplet: int = 4) -> list[tuple[int, ...]] | None:
    """The hemistichs that rhyme with each other, by index. ``couplet`` is how many lines a couplet of a mostazad
    takes: four with a piece after each hemistich, three with one after both."""
    if form in ("ghazal", "qasida"):
        return [(0, *range(1, count, 2))]
    if form == "qeta":
        return [tuple(range(1, count, 2))]
    if form == "masnavi":
        return [(i, i + 1) for i in range(0, count - 1, 2)]
    if form in ("robai", "dobeyti"):
        return [tuple(i for i in (0, 1, 3) if i < count)]
    if form == "mostazad" and couplet == 3:
        return [(0, *range(1, count, 3)), tuple(range(2, count, 3))]
    if form == "mostazad":
        return [tuple(2 * i + piece for i in (0, *range(1, count // 2, 2))) for piece in (0, 1)]
    return None


def _shared(tails: list[str], need: int) -> str:
    """The longest ending at least ``need`` of ``tails`` have."""
    for size in range(max(map(len, tails)), 0, -1):
        counts: dict[str, int] = {}
        for t in tails:
            if len(t) >= size:
                counts[t[-size:]] = counts.get(t[-size:], 0) + 1
        if counts and max(counts.values()) >= need:
            return max(counts, key=lambda k: (counts[k], k))
    return ""


def rhyme_of(lines: list[str], indexes: tuple[int, ...], tolerance: float = TOLERANCE, optional: int = 0, couplet: int = 2) -> Rhyme:
    """The rhyme ``indexes`` share; the first ``optional`` of them may rhyme or not
    (a robāʿī's first line), so they're checked but don't decide it. ``couplet`` is how many lines a couplet takes."""
    written = [words(lines[i]) for i in indexes]
    every = [[k for _, k in w] for w in written]
    optional = optional if len(every) - optional >= 2 else 0
    ends = every[optional:]
    if len(ends) < 2 or not all(every):
        return Rhyme(indexes, abstention="too_few_lines")
    need = len(ends) - int(len(ends) * tolerance)
    letters = _shared(["".join(e) for e in ends], need)
    radif: list[str] = []
    while True:
        at = [e[-len(radif) - 1] for e in ends if len(e) > len(radif)]
        candidate = [_shared(at, 0) if not at else max(set(at), key=at.count), *radif]
        joined = "".join(candidate)
        if sum(e[-len(candidate):] == candidate for e in ends) < need or not letters.endswith(joined) \
                or len(letters) <= len(joined):
            break
        radif = candidate
    qafiya = letters[:len(letters) - len("".join(radif))]
    if not qafiya:
        return Rhyme(indexes, abstention="no_shared_rhyme")
    rhyme_words = tuple(w[-len(radif) - 1][0] if len(w) > len(radif) else "" for w in written)
    off = tuple(i for i, e in zip(indexes, every) if not "".join(e).endswith(letters))
    seen, again = {}, []
    for i, w in zip(indexes, rhyme_words):
        if (k := key(w)) and i not in off:
            if k in seen:
                first, at = seen[k]
                again.append(Repeat(first, (at, i), i // couplet - at // couplet))
            seen[k] = seen.get(k, (w,))[0], i
    radif_written = next((" ".join(x for x, _ in w[-len(radif):]) for w in written[optional:]
                          if [k for _, k in w[-len(radif):]] == radif), "") if radif else ""
    return Rhyme(indexes, radif_written, qafiya, rhyme_words, off, tuple(dict.fromkeys(r.word for r in again)), again=tuple(again))


def inner(lines: list[str], r: Rhyme) -> tuple[int, ...]:
    """The hemistichs outside the rhyme that end in it too. Without a radif one or two letters agree by chance about as
    often as by design, so then nothing short of all of them counts."""
    radif, found = [k for _, k in words(r.radif)], []
    rest = [i for i in range(len(lines)) if i not in r.lines]
    for i in rest:
        ends = [k for _, k in words(lines[i])]
        word = ends[-len(radif) - 1] if len(ends) > len(radif) else ""
        if ends[len(ends) - len(radif):] == radif and word.endswith(r.qafiya) and (radif or word != r.qafiya):
            found.append(i)
    return tuple(found) if radif or len(r.qafiya) > 2 or len(found) == len(rest) > 2 else ()


def scan(lines: list[str], form: str, tolerance: float = TOLERANCE) -> list[Rhyme]:
    """One Rhyme per group of rhyming hemistichs: one for most forms, one per
    couplet in a masnavi, the lines' and then the pieces' in a mostazad. An unknown form abstains."""
    lines = [line for line in lines if line.strip()]
    couplet = 2
    if form == "mostazad":
        size = [len(key(line)) for line in lines]
        couplet = 3 if len(size) % 3 == 0 and all(c < min(a, b) for a, b, c in zip(size[::3], size[1::3], size[2::3])) else 4
    found = groups(len(lines), form, couplet)
    if found is None:
        return [Rhyme((), abstention="form_unknown")]
    optional = 1 if form in ("ghazal", "qasida", "robai", "dobeyti", "mostazad") else 0
    out = [rhyme_of(lines, g, tolerance, optional, couplet) for g in found]
    return out if len(out) != 1 or out[0].abstention else [replace(out[0], inner=inner(lines, out[0]))]
