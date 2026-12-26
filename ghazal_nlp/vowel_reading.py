"""خوانش: one spelling and one sound for a marked reading, whatever its source's marking.

Sources write one pronunciation in different ways: قِیْقاق and قَیْقاق, بوُد and بُود, خانه
and خانِه; and one marking for different ones: دِین is deyn in Dehkhoda and din in
Steingass. ``read`` gives each letter the sounds its marks allow under its source's
convention (vowels-conventions.tsv); a Latin transcription, when given, chooses among
them. Where more than one is left, the spot is flagged and stays as the source wrote it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path

from . import vowels as v

SOUND = dict(zip("بپتطثسصجچحهخدذزضظرژشغقفکگلمنوی", "bpttsssjčhhxdzzzzržšqqfkglmnvy")) | dict.fromkeys("عءأإؤئاآ", "'")
SHORT = {v.FATHA: "a", v.KASRA: "e", v.DAMMA: "o", v.FATHATAN: "an", v.KASRATAN: "en", v.DAMMATAN: "on", v.DAGGER: "â"}
MARK = {s: m for m, s in SHORT.items()}
SPELT = {"š": ("š", "sh"), "č": ("č", "ch", "c"), "ž": ("ž", "zh"), "x": ("x", "kh"), "q": ("q", "gh", "y"), "'": ("'", "", "y"), "v": ("v", "w"),
         "e": ("e", "I"), "o": ("o", "U"), "i": ("i", "I"), "u": ("u", "U"), "iy": ("iy", "Iy", "i", "I", "iyy", "Iyy"), "ey": ("Y",), "ow": ("W", "ow")}
SUN = "تثدذرزسشصضطظن"
NONE, ANY = ("",), ("", "a", "e", "o")
QUIET = "\u06e1"
VOWELS, MARKS = v.VOWELS | {QUIET}, v.HARAKAT | {QUIET}
LONG_SUKUN = re.compile(f"({v.KASRA}{v.SHADDA}?[یيى]|{v.DAMMA}{v.SHADDA}?و){v.SUKUN}")
OWN_GAF = re.compile(r"\w?گ|(?:بی|بد|پر|هم|خوش|کم|سست|دو|سه|یک|سرخ|سیاه|شاه|موی)[رست]گ")
KHWA, KHO = re.compile(r"خوا(?!رج|رق|نین|ص|ت|ط|$|\W)"), re.compile("خو[درش]")
IPA = (("d͡ʒ", "ǰ"), ("t͡ʃ", "č"), ("dʒ", "ǰ"), ("tʃ", "č"), ("aː", "â"), ("ɑː", "â"), ("ɒː", "â"), ("iː", "ī"), ("uː", "ū"), ("eː", "ē"), ("oː", "ō"), ("j", "y"), ("ǰ", "j"),
       *zip("æäɑɒɐɛɪʊɔʃʒɣɢɡχʔɾɹɦʁɵʰʲˈˌː", "aaââaeiuošžqqgx'rrhqō" + " " * 5))


@dataclass(frozen=True, slots=True)
class Said:
    """``sound`` has one sign a phoneme (ow is o). In it ? is a vowel that may be missing and a Persian
    letter one whose sound is open; a last ه after a or e is e, and so is the a of آلودَگی. ``flags`` are (letter index, what is open, usual or disputed);
    ``sure`` is the sound without what is only the source's usual way."""
    form: str
    sound: str
    sure: str
    flags: tuple[tuple[int, str], ...] = ()
    latin: bool = False


@lru_cache(maxsize=None)
def conventions(path: Path = v.DATA / "vowels-conventions.tsv") -> dict[str, dict[str, str]]:
    """Each source's row; another table of the same columns can be given."""
    head, *rows = [x.split("\t") for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("# ")]
    return {row[0]: dict(zip(head, row)) for row in rows}


def latin(text: str, letters: str = "") -> str:
    """A transcription in our signs. ``letters``: iu where a plain i or u is short, eo where a plain e or o is long."""
    text = re.sub("[ġğǧ]", "q", unicodedata.normalize("NFC", text.lower()))
    text = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c) or c in "\u0302\u0304\u030c\u0361"))
    ipa = re.search("[/ɒæʃʒː]", text)
    if ipa:
        for a, b in IPA:
            text = text.replace(a, b.strip())
    text = text.translate(str.maketrans("ʻʿʾʼ’‘`ʔāàǰ", "''''''''ââj"))
    for a, b in (*((x, x.upper()) for x in "iu" if x in letters), *((x, y) for x, y in ("ei", "ou") if x in letters)):
        text = text.replace(a, b)
    text = "".join(c if c in "âščžIUēīōūîû" else unicodedata.normalize("NFD", c)[0] for c in text)
    text = re.sub(r"[^a-zâščžIUēīōūîû']", "", text)
    if "e" in letters or ipa:
        text = re.sub("a[iI]", "ay", re.sub("a[uU]", "aw", text))
    text = re.sub(r"(?:[ao]w|[ao]v)(?![aeiouâIUvwēīōūîû])", "W", text)
    text = re.sub(r"(?:[ae]yy?|e[iI])(?![aeiouâIUyēīōūîû])", "Y", text)
    return text.translate(str.maketrans("ēīōūîû", "iiuuiu")).strip("'")


def _clean(form):
    """The library's one encoding, but ـِیْ and ـُوْ, ey and ow in one source and ī and ū in another, keep their marks: QUIET stands for that sukun."""
    return v.canonicalize(LONG_SUKUN.sub(r"\1" + QUIET, form))


def _level(sound):
    """ow is o, a glide follows i before a vowel and is never doubled there, after a consonant iy before a vowel is y
    (hadiye, hadye), nothing is heard doubled at the end."""
    sound = re.sub("i(?=[aeoâu])|iyy", "iy", re.sub("iyy?(?=')", "i", sound).replace("ow", "o").replace("aâ", "â"))
    sound = re.sub("(?:(?<=[^aeiouâ'.|])|(?<=[^.|]'))iy(?=[aeoâu?وهةی])", "y", sound)
    return re.sub(r"(.)\1\1", r"\1\1", re.sub(r"([^aeiouâ?])\1$", r"\1", sound)).lstrip("'")


def _glide(u, i):
    """و or ی at ``i`` is a consonant, by its place, its marks or what follows."""
    letter, marks = u[i]
    before, after = u[i - 1], u[i + 1][0]
    if not before[0].isalpha() or set(marks) & SHORT.keys() - {v.DAGGER} or v.SHADDA in marks and (after.isalpha() or letter == "و"):
        return True
    silent = letter == "و" and not u[i + 2][0].isalpha() and v.DAMMA in before[1] and u[i - 2][0].isalpha()
    if letter == "و" and after == "ی" and v.SHADDA in u[i + 1][1] and not u[i + 2][0].isalpha() and v.DAMMA not in before[1]:
        return True
    if after in ("و", "ی") and v.SUKUN not in marks and not VOWELS & set(u[i + 1][1]) and (letter == after == "ی" and v.SHADDA not in u[i + 1][1] and (u[i + 2][0] or before[0] == "و") or v.FATHA in before[1] and letter != after and not _glide(u, i + 1)):
        return True
    return after == "ا" and not silent or v.SUKUN not in marks and (before[0] == "آ" or before[0] == "ا" and u[i - 2][0].isalpha())


def _from_heh(u, i):
    """Is گ at ``i`` that of a base in a silent ه (آلوده, آلودگی)? Not where it is the word's own: سگی, بدرگی."""
    word = re.split(r"\W", "".join(c for c, _ in u[2:i + 1]))[-1]
    return u[i][0] == "گ" and u[i + 1][0] == "ی" and not u[i + 2][0].isalpha() and not OWN_GAF.fullmatch(word)


def _marked(u, i):
    """Has the part of the word around ``i`` a mark?"""
    a, b = i, i
    while u[a - 1][0].isalpha():
        a -= 1
    while u[b][0].isalpha():
        b += 1
    return any(MARKS.intersection(marks) for _, marks in u[a:b])


def _long(u, i, how):
    """What the vowel letter و or ی at ``i`` can say, as (sound, vowel after it)."""
    (letter, marks), (_, before), end = u[i], u[i - 1], not u[i + 1][0].isalpha()
    high, close, glide, mark, bare, wide = ("u", "ow", "v", v.DAMMA, "vav", "damma_vav") if letter == "و" else ("i", "ey", "y", v.KASRA, "yeh", "kasra_yeh")
    every = {(high, ""), (close, ""), (glide, "")}
    if v.DAGGER in marks:
        return {("â", "")}
    if v.SHADDA in marks:
        return {(close if v.FATHA in before else high, "")}
    if QUIET in marks and how["kasra_sukun"] != "open":
        return {("ow", ""), ("o", "")} if letter == "و" and how["kasra_sukun"] == "ey" else {(close if how["kasra_sukun"] == "ey" else high, "")}
    if QUIET in marks:
        return {(high, ""), (close, ""), *([("o", "")] if letter == "و" else [])}
    if v.SUKUN in marks:
        return {(close, "")} if v.FATHA in before and how["diphthong"] == "yes" else {(high, ""), (close, "")}
    if mark in before:
        if letter == "و" and u[i + 1][0] == "ی" and not MARKS & set(u[i + 1][1]):
            every = every | {("o", "")}
            return every if how[wide] != "u" else {("u", ""), ("v", "")}
        if how[wide] == "ey" and end and u[i - 2][0].isalpha():
            return {("i", ""), ("ey", "")}
        return {"u": {("u", "")}, "i": {("i", "")}, "ey": {("ey", "")}, "o": {("ow", ""), ("o", "")}}.get(how[wide], every | ({("o", "")} if letter == "و" else set()))
    if v.FATHA in before:
        final = {("â", "")} if letter == "ی" and end and u[i - 2][0].isalpha() else set()
        return {(close, "")} | final if end or how["consonant"] == "none" else {(close, ""), *product((glide, glide * 2), ANY[1:])}
    if VOWELS.intersection(before):
        return set(product((glide,), NONE if end or how["consonant"] == "none" and v.SUKUN not in before else ANY[v.SUKUN in before:]))
    after, bare_after = u[i + 1][0], not MARKS & set(u[i + 1][1])
    if letter == "و" and end and u[i - 1][0] == "ی":
        return every | {("o", "")}
    if letter == "ی" and end and u[i - 1][0] == "ا":
        return {("i", ""), ("ey", "")}
    if letter == "ی" and end and u[i - 1][0] == "و" and not _glide(u, i - 1):
        return {("i", ""), ("y", "")}
    silent = after in ("ه", "ت")[:1 + (letter == "ی")] and bare_after and not u[i + 2][0].isalpha() and how["consonant"] == "open"
    if not silent and (how[bare] == high or letter == "ی" and end):
        if letter == "و" and (after == "ی" != u[i + 2][0] or end and SHORT.keys() & set(u[i - 2][1])):
            return {("u", ""), ("v", "")}
        if letter == "ی" and after == "و" and bare_after:
            return {("i", ""), ("y", ""), ("iy", "")}
        return {(high, ""), ("o", "")} if letter == "و" and u[i - 1][0] == "د" and not u[i - 2][0].isalpha() else {(high, "")}
    return every | {("o" if letter == "و" else "iy", ""), *product((glide, glide * 2) + ("iy",) * (letter == "ی"), NONE if end else ANY[1:])}


def _allowed(u, i, how):
    """The (sound, short vowel after it) pairs the marks at ``i`` allow. ``u`` is padded with two empty letters at each end."""
    letter, marks = u[i]
    (last, before), (after, own) = u[i - 1], u[i + 1]
    given = next((SHORT[m] for m in marks if m in SHORT), None)
    consonant = last.isalpha() and (last not in "اآوی" or last in "وی" and _glide(u, i - 1))
    rest, end, alone = "".join(c for c, _ in u[i:]), not after.isalpha(), consonant and not VOWELS.intersection(before)
    if not letter.isalpha():
        return {("", "")}
    if letter == "آ":
        return {("'â", "")}
    if letter == "ا" and last.isalpha():
        if given == "an" or v.FATHATAN in before:
            return {("", given or "")}
        if given and given != "â":
            moved = given == "a" and alone
            return {("â", "")} if moved and how["moved_alef"] == "long" else {("'", given)} | ({("â", "")} if moved and how["moved_alef"] == "open" else set())
        silent = after == "ل" and {v.DAMMA, v.KASRA} & set(before) or end and last == "و" and not _glide(u, i - 1)
        return {("" if silent else "â", "")}
    kho = last == "خ" and v.KASRA not in before and (KHWA.match(last + rest) or KHO.match(last + rest) and (given or {v.FATHA, v.DAMMA} & set(before)))
    if letter == "و" and kho:
        return {("" if after == "ا" else "o", "")}
    if letter in "وی" and not _glide(u, i):
        return _long(u, i, how)
    if letter == "ة":
        return {("t", ""), ("", "")}
    if letter == "ا" and last and not last.isalpha() and after == "ل" and not given:
        return {("", "")}
    if letter == "ل" and last == "ا" and v.SHADDA in own and after in SUN and not given:
        return {("", "")}

    sound = SOUND.get(letter, letter)
    sounds = {sound * 2 if v.SHADDA in marks else sound}
    if letter == "ی" and v.KASRA in before:
        sounds = {"iy"}
    elif letter == "ی" and alone:
        sounds = {sound} if after == "ی" and not MARKS & set(own) else {"iy"} if not u[i - 2][0].isalpha() or v.SUKUN in u[i - 2][1] or v.SHADDA in marks and how["consonant"] == "none" else {sound, "iy", sound * 2} if v.SHADDA in marks else {sound, "iy"}
    elif letter == "ه" and end and last in ("و", "ی") and not MARKS & set(before) and how["consonant"] == "open":
        sounds = {"h", ""}
    elif letter == "ه" and end and last.isalpha() and not (last == "ل" and [c for c, _ in u[i - 3:i]] == ["ا", "ل", "ل"]) and (alone or {v.FATHA, v.KASRA} & set(before)) and not (v.SUKUN in marks and v.FATHA in before) and not given:
        if not u[i - 2][0].isalpha():
            sounds = {"h", ""} if last == "ب" else {""} if last + letter in ("که", "چه", "سه") or last == "ن" and v.FATHA in before else {"h"}
        elif v.SUKUN in marks:
            sounds = {"", "h"}
        elif v.FATHA not in before or how["fatha_heh"] != "h":
            sounds = {""} if (how["fatha_heh"] == "a" if v.FATHA in before else v.KASRA in before or how["heh"] == "e") else {"", "h"}

    vowel_letter = after in ("و", "ی") and not _glide(u, i + 1)
    if letter == "خ" and given != "e" and (KHWA.match(rest) or KHO.match(rest) and (given or VOWELS & set(own))):
        vowels = NONE
    elif given in ("a", "â") and after == "ا" and not SHORT.keys() & set(own) - {v.DAGGER, v.FATHATAN} or given == "e" and after == "ی" and not vowel_letter:
        vowels = NONE
    elif given and vowel_letter:
        said = _long(u, i + 1, how)
        vowels = {"" if x in ("u", "i", "ow", "ey", "o", "â") else given for x, _ in said}
    elif given:
        vowels = (given,)
    elif end and [c for c, _ in u[i + 2:i + 4]] == ["ا", "ل"] and not SHORT.keys() & set(u[i + 2][1]):
        vowels = ANY
    elif v.SUKUN in marks or end or after in ("ا", "آ"):
        vowels = NONE
    elif vowel_letter:
        vowels = NONE if len(_long(u, i + 1, how)) == 1 else ANY
    elif letter == "ل" and [c for c, _ in u[i - 2:i]] == ["ا", "ل"] and after == "ه" and not u[i + 2][0].isalpha():
        vowels = ("â",)
    elif after == "ه" and not MARKS.intersection(own) and not u[i + 2][0].isalpha():
        vowels = ANY[1:] if not last.isalpha() else ("e",) if how["heh"] == "e" else ANY
    elif {"و": v.DAMMA, "ی": v.KASRA}.get(after, "-") in own and v.SHADDA not in own and how["moved"] == "long":
        vowels = NONE
    else:
        vowels = NONE if how["consonant" if _marked(u, i) else "unmarked"] == "none" and last.isalpha() or letter == after == "ل" and last == "ا" and u[i + 2][0] == "ه" else ANY
    if len(both := {SHORT[m] for m in marks if m in SHORT} - {"â"}) > 1:
        vowels = both
    pairs = set(product(sounds, vowels))
    if letter in "وی" and given == {"و": "o", "ی": "e"}[letter] and v.SHADDA not in marks and alone:
        long = {({"و": "u", "ی": "i"}[letter], "")}
        return long if how["moved"] == "long" else pairs | long
    return pairs | {("o", "")} if letter == "و" and last and not last.isalpha() and not VOWELS & set(marks) else pairs


def _any(u, i):
    """Every pair the letter at ``i`` can have, whatever its marks, and how a transcription may write its own sound."""
    letter, last, after = u[i][0], u[i - 1][0], u[i + 1][0]
    around = last + "".join(c for c, _ in u[i:])
    if not letter.isalpha():
        return {("", ""): NONE}
    if letter == "آ":
        return {("'â", ""): ("'â", "â")}
    if letter == "و" and KHWA.match(around):
        return {("", ""): ("", "w", "v")}
    if letter == "و" and KHO.match(around):
        return {("o", ""): ("o", "U", "wU", "wa", "a", "W"), ("u", ""): ("u",)}
    if letter == "ا" and last.isalpha():
        pairs = [("â", ""), *(("'", x) for x in ANY), ("", ""), *([("", "an")] if not after.isalpha() else [])]
    elif letter in "وی" and last.isalpha():
        pairs = [(x, "") for x in (("u", "o", "ow") if letter == "و" else ("i", "ey", "â"))] + [*product(("v", "vv") if letter == "و" else ("y", "yy", "iy"), ANY)]
    elif letter == "ة":
        pairs = [("t", ""), ("", ""), ("h", "")]
    else:
        sound = SOUND.get(letter, letter)
        pairs = [*product((sound, sound * 2), ANY + ("an", "â") * (not after.isalpha() or after in "اه")), *([("", "")] if letter in "هل" else []),
                 *([("t", x) for x in ANY] if letter == "ه" and (after == "ا" or not after.isalpha()) else []), *([("o", "")] if letter == "و" and last and not last.isalpha() else [])]
    return {(own, x): ("n", "m") if letter == "ن" and after in ("ب", "پ") and own == "n" else _spelt(own) for own, x in pairs}


def _spelt(sound):
    """How a transcription may write our sound."""
    if len(sound) == 2 and sound[0] == sound[1]:
        return *(x * 2 for x in SPELT.get(sound[0], sound[0]) if x), *(x[0] + x for x in SPELT.get(sound[0], ()) if len(x) == 2)
    return SPELT.get(sound, (sound,))


def _align(u, said, allowed):
    """The pair of each letter that together spell out ``said``, the fewest of them outside ``allowed``; or None."""
    ways = [_any(u, i) for i in range(2, len(u) - 2)]

    @lru_cache(None)
    def walk(i, j):
        if i == len(ways):
            return (0, ()) if j == len(said) else None
        best = None
        level = {_level(own + x) for own, x in allowed[i]}
        for (own, vowel), spellings in ways[i].items():
            for a in spellings:
                if not said.startswith(a, j):
                    continue
                for b in _spelt(vowel) if vowel else NONE:
                    if said.startswith(b, j + len(a)) and (tail := walk(i + 1, j + len(a) + len(b))):
                        cost = tail[0] + .1 * (own == "'" and not a and vowel != "" and u[i + 2][0] != "ا") + (_level(own + vowel) not in level and (own[:1] != own[1:] or _level(own[1:] + vowel) not in level))
                        if best is None or cost < best[0]:
                            best = cost, ((own, vowel), *tail[1])
        return best
    found = walk(0, 0)
    return found and found[1]


def _spell(u, i, pairs, chosen, sure):
    """The house marks of the letter at ``i``: ``chosen`` its pair, ``sure`` when a transcription settled it."""
    marks = set(u[i][1])
    if chosen is None:
        return marks
    (own, vowel), (after, theirs), following = chosen, u[i + 1], pairs[i + 1]
    if following is None and after in ("و", "ی") and not vowel:
        return marks
    then = following[0] if following else None
    if u[i][0] in ("و", "ی") and own and not vowel and then not in ("ow", "ey") and SHORT.keys() & marks and (after in ("و", "ی") or v.DAMMA in u[i - 1][1]):
        return marks  # نُوِیس without its kasra would be nuys
    keep = marks - MARKS | marks & {v.SHADDA, *({v.DAGGER} if "ا" not in (u[i][0], after) else ())}
    if own[:1] == own[1:] and own or own == "iyy":
        keep.add(v.SHADDA)
    if vowel:
        return marks if vowel == "â" else keep | {MARK[vowel]}
    if own in ("ow", "ey"):
        return keep | ({v.SUKUN} if after.isalpha() else marks & {v.SUKUN})
    if then in ("ow", "ey", "iy", "o") and after in ("و", "ی"):
        return keep | {v.FATHA if then in ("ow", "ey") else v.KASRA if then == "iy" else v.DAMMA}
    if then in ("â", "i") and after == "ی" and (v.SHADDA in theirs or then == "â"):
        return marks
    plain = not after.isalpha() or then in ("u", "i", "â", "'â") or own in ("u", "i", "o", "â", "'â") or not u[i][0].isalpha() or after == "ا"
    return keep | (marks & {v.SUKUN} if plain or not sure else {v.SUKUN})


def shared(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """The convention of a spelling several sources share: that of those which write every sukun, for its marks are
    theirs; else any may have written it, and only what all agree on is settled."""
    rows = [row for row in rows if row["sukun"] == "all"] or rows
    cells = {k: {row[k] for row in rows} for k in rows[0]}
    return {k: max(x) if len({y.rstrip("?") for y in x}) == 1 else "" if k == "latin" else "open" for k, x in cells.items()}


def read(form: str, source: str | Mapping[str, str] | None = None, said: str | None = None) -> Said:
    """``form`` in the house spelling with its sound. ``source``: an id of the conventions table or a row like
    its rows; None is a source nothing is known of. ``said``: a Latin or IPA transcription of the same word."""
    how = source if isinstance(source, Mapping) else conventions()[source or "-"]
    whole = _clean(form)
    if v.FATHA + "ا" in whole and how["kasra_yeh"].startswith("ey"):
        how = {**how, "kasra_yeh": "open", "damma_vav": "open"}
    lexical, ending = v.split_terminal(whole)
    pad = [["", ""], ["", ""]]
    u = pad + v.slots(lexical + v.SUKUN * (v.SUKUN in ending and lexical.endswith("ه"))) + pad
    allowed = [_allowed(u, i, how) for i in range(2, len(u) - 2)]
    usual = [_allowed(u, i, {k: x.rstrip("?") for k, x in how.items()}) for i in range(2, len(u) - 2)]
    marked = [_allowed(u, i, {**dict.fromkeys(how, "open"), "diphthong": "yes"}) for i in range(2, len(u) - 2)] if said else []
    found = _align(u, latin(said, how["latin"]), marked) if said else None
    allowed = marked if found else allowed
    if found and not v.is_marked(form):
        allowed = [{pair} for pair in found]
    flags = [(len(allowed), "latin")] if said and not found else []
    pairs, sound, sure, glottal = [None, None], "", "", latin(said or "'")
    for i, options in enumerate(allowed):
        sounds = {_tone(own, x) for own, x in options}
        if found:
            own, vowel = found[i]
            if own == "'" and vowel and u[i + 2][0] != "ا" and i > 1 and "'" not in glottal and u[i + 3][0].isalpha() and not v.is_marked(form):
                flags.append((i, "'"))
            if {_tone(own, vowel), _tone(own[1:], vowel) if own[:1] == own[1:] else ""} & sounds:
                options, sounds = {found[i]}, {""}
            else:
                flags.append((i, "latin " + own + vowel))
        pairs.append(next(iter(options)) if len(options) == 1 else ("o", "") if sounds == {"o|"} else None)
        said_so, carried = _show(options, u, i + 2), len(sounds) > 1 and u[i + 3][0] in ("و", "ی") and not _glide(u, i + 3)
        habit = _show(usual[i], u, i + 2) if len(sounds) > 1 and len({_tone(own, x) for own, x in usual[i]}) == 1 and not found else said_so
        if u[i + 2][0] in ("ه", "ة") and u[i][0].isalpha() and not u[i + 3][0].isalpha():
            sound, sure = (x[:-1] + "e" * (not y) if x[-1:] == "a" and y in ("", "ه", "ة") else x for x, y in ((sound, habit), (sure, said_so)))
        elif _from_heh(u, i + 2):
            sound, sure = (re.sub("a$", "e", x) for x in (sound, sure))
        sound, sure = sound + habit, sure + said_so
        if len(sounds) > 1 and not carried:
            flags.append((i, "usual" if habit != said_so else "vowel" if len({own for own, _ in options}) == 1 else u[i + 2][0]))
    pairs += [None, None]
    spelt = [[u[i][0], "".join(_spell(u, i, pairs, pairs[i], bool(found)))] for i in range(2, len(u) - 2)]
    return Said(v.split_terminal(v._render(spelt).replace(QUIET, v.SUKUN))[0], _level(sound), _level(sure), tuple(sorted(flags)), bool(found))


def _tone(own, vowel):
    return _level(own + "|" + vowel).replace("iy|", "y|")


def _show(options, u, i):
    """The letter at ``i`` in the sound string."""
    owns, vowels = {own for own, _ in options}, {x for _, x in options}
    if owns == {"y", "iy"}:
        owns = {"y"}
    if owns == {"o", "ow"}:
        return "o"
    own = next(iter(owns)) if len(owns) == 1 else u[i][0]
    if len(vowels) == 1:
        return own + next(iter(vowels))
    return own + "?" * (len(owns) == 1 and (u[i + 1][0] not in ("و", "ی") or _glide(u, i + 1)))


EXPAND = {"?": (*ANY, "i"), "ا": ("â", "'a", "a"), "ه": ("", "h", "e", "ah"), "ة": ("t", "", "e", "at"),
          "و": ("u", "o", "v", "vv", *map("".join, product(ANY, ("v", "vv"), ANY[1:]))),
          "ی": ("i", "ey", "â", *map("".join, product((*ANY, "i"), ("y", "yy"), ANY)))}


@lru_cache(maxsize=65536)
def _meet(a: str, b: str) -> bool:
    """Is there one sound that both could be?"""
    if a[:1] in EXPAND or b[:1] in EXPAND:
        a, b = (a, b) if a[:1] in EXPAND else (b, a)
        return any(_meet(_level("." + x + a[1:])[1:], b) for x in EXPAND[a[0]])
    return a == b if not a or not b else a[0] == b[0] and _meet(a[1:], b[1:])


def same(a: Said, b: Said) -> bool | None:
    """Are two readings of one word the same? None when they may be: a spot is open, or only a doubling
    differs, which sources seldom show everywhere."""
    if a.sound == b.sound and not EXPAND.keys() & set(a.sound):
        return True
    x, y = (s.sure.replace("'", "") if "'" in [why for _, why in a.flags + b.flags] else s.sure for s in (a, b))
    single = [re.sub(r"(.)\1", r"\1", z) for z in (x, y)]
    return None if _meet(x, y) or _meet(*single) else False
