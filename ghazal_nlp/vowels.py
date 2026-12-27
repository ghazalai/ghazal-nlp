"""مصوت‌گذاری: Persian word readings with source evidence and an unknown-word model.

Tokens are canonicalized mechanically, merging only encodings of one spelling.
The marks on a token's last letter are syntax (the ezāfe, an Arabic case
ending, a pausal sukun) and are split off. The remaining marked forms of a
skeleton group into readings: two forms are two readings only when they write
different vowels on the same letter, since an unmarked letter says nothing. A
skeleton with one reading is settled. Dictionary pronunciations can also establish
a reading without marks when all vowels are already written as letters.
"""

from __future__ import annotations

import json
import marshal
import re
import unicodedata
from collections import Counter
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from .text import fold

DATA = Path(__file__).parent / "data"
SNAPSHOT = "Ganjoor API snapshot api-2026-08-03, every poem's text with the editors' marks (ganjoor.poems)"

ZWNJ, ZWJ, TATWEEL = "\u200c", "\u200d", "\u0640"
FATHATAN, DAMMATAN, KASRATAN = "\u064b", "\u064c", "\u064d"
FATHA, DAMMA, KASRA, SHADDA, SUKUN = "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"
HAMZA, HAMZA_BELOW, HEH = "\u0654", "\u0655", "ه"
VOWELS = frozenset(FATHATAN + DAMMATAN + KASRATAN + FATHA + DAMMA + KASRA + SUKUN + "\u0670")
HARAKAT = VOWELS | {SHADDA}
DAGGER, LONG = "\u0670", {"ا": FATHA, "و": DAMMA, "ی": KASRA}

MARKS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u08d3-\u08ff"
TOKEN = re.compile(rf"(?:[^\W_]|[{MARKS}{ZWNJ}{ZWJ}{TATWEEL}])+")
PERSIAN = re.compile("[ؠ-يٮ-ۿ]")
_PLAIN_WORD = re.compile("[بپتطثسصجچحهخدذزضظرژشغقفکگلمناآویعءئأإؤة]+(?:‌[بپتطثسصجچحهخدذزضظرژشغقفکگلمناآویعءئأإؤة]+)*")
MARKS_AFTER_CONTROL = re.compile(rf"([{ZWNJ}{ZWJ}]+)([{MARKS}]+)")
MADDA = re.compile(f"(?<=آ)[{''.join(HARAKAT)}]+")
SILENT = re.compile(f"[وف]{FATHA}ال?.[{FATHA}{DAMMA}{KASRA}]?[{SUKUN}{SHADDA}]")
EITHER = re.compile(f"({KASRA}{SHADDA}?ی|{DAMMA}{SHADDA}?و){SUKUN}(?!{HAMZA})")

# ۀ is written هٔ, and repaired where NFD already turned its ه into Kurdish ە;
# then decomposed hamza carriers are composed.
REWRITES = (
    ("\u06c0", HEH + HAMZA), ("\u06d5" + HAMZA, HEH + HAMZA), ("ا" + HAMZA, "أ"), ("ا" + HAMZA_BELOW, "إ"),
    ("و" + HAMZA, "ؤ"), ("ي" + HAMZA, "ئ"), ("ی" + HAMZA, "ئ"),
)
FOLD = str.maketrans("يىۍكڪ", "یییکک")

TERMINAL = {KASRA: "ezafe", HAMZA: "ezafe_he", DAMMA: "i3rab", FATHA: "i3rab", DAMMATAN: "i3rab",
            KASRATAN: "i3rab", FATHATAN: "i3rab", SUKUN: "pausal"}

# The folds a search index makes and a lexicon refuses, each priced by the build.
REFUSED_FOLDS = {
    "teh_marbuta": {"ة": HEH},
    "hamza_carriers": {"أ": "ا", "إ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ی"},
    "alef_maddah": {"آ": "ا"},
    "zwnj": {ZWNJ: "", ZWJ: ""},
    "heh_hamza": {HAMZA: ""},
}


def tokens(text: str) -> list[str]:
    """Word tokens, with their marks, ZWNJ and tatweel inside them."""
    return TOKEN.findall(text)


def is_persian(token: str) -> bool:
    return bool(PERSIAN.search(token))


def slots(form: str) -> list[list[str]]:
    """[letter, marks] pairs, each mark once; marks before the first letter modify nothing."""
    out = []
    for ch in form:
        if not unicodedata.combining(ch):
            out.append([ch, ""])
        elif out and ch not in out[-1][1]:
            out[-1][1] += ch
    return out


def _render(parsed) -> str:
    return "".join(letter + "".join(sorted(marks, key=unicodedata.combining)) for letter, marks in parsed)


def skeleton(form: str) -> str:
    return "".join(ch for ch in form if not unicodedata.combining(ch))


def consonant(parsed, j: int) -> bool:
    """و or ی at ``j`` is a consonant: marked, before ا (not the Arabic ـوا or ـوال),
    or ی before a long و."""
    letters = "".join(ch for ch, _ in parsed[j:j + 3])
    return bool(set(parsed[j][1]) & (VOWELS | {SHADDA})) or letters[1:2] == "ا" and not (
        letters[0] == "و" and (j + 2 == len(parsed) or letters[2] == "ل")) \
        or letters[:2] == "یو" and not consonant(parsed, j + 1)


def editorial(form: str) -> str:
    """Short vowels without carrier marks. A vowel before و or ی is dropped only
    when that letter is a long vowel. Repeated until stable."""
    parsed = slots(form)
    for i, (ch, marks) in enumerate(parsed):
        marks = marks.replace("\u0670", "")
        following = parsed[i + 1] if i + 1 < len(parsed) else ("", "")
        if ch == "خ" and following == ["و", ""] and i + 2 < len(parsed) and parsed[i + 2][0] == "ا":
            marks = marks.replace(FATHA, "")
        parsed[i][1] = marks
        carrier = following[0] in "اآوی" and following[0] and not set(following[1]) & (VOWELS | {SHADDA}) \
            and not (following[0] in "وی" and consonant(parsed, i + 1))
        redundant = FATHA if carrier and following[0] in "اآ" else KASRA if carrier and following[0] == "ی" else DAMMA if carrier and following[0] == "و" else ""
        if ch == "آ" or ch == "ا" and i:
            parsed[i][1] = "".join(m for m in marks if m not in (FATHA, KASRA, DAMMA, SUKUN, "\u0670"))
        elif redundant:
            parsed[i][1] = marks.replace(redundant, "")
    out = _render(parsed)
    return out if out == _render(slots(form)) else editorial(out)


def _long(parsed, i: int) -> bool:
    """The bare ا, و or ی at ``i`` is read long with no mark on the letter before it."""
    (before, _), (ch, marks) = parsed[i - 1], parsed[i]
    if not i or ch not in LONG or HARAKAT.intersection(marks) or not before.isalpha() or before == "آ":
        return False
    first, after = i == 1 or not parsed[i - 2][0].isalpha(), "".join(ch for ch, _ in parsed[i + 1:i + 3])
    if ch != "ا":
        return before not in "وی" and (before != "ا" or first) and not consonant(parsed, i) and (ch, after) != ("و", "ال")
    prior = set() if first else VOWELS.intersection(parsed[i - 2][1])
    return before != "ا" and (before not in "وی" or first or DAMMA not in prior and bool(before == "ی" or prior or after and after[0] != "ل")
                               and (parsed[i - 2][0] + before != "خو" or SUKUN in prior))


def house(form: str, keep=None) -> str:
    """No mark that only repeats a long vowel's letter: سال, پیش and دور, not سَال, پِیش and دُور. A consonant و or ی keeps
    its own (نِوِیس, جُوَان, خَوَاصّ beside خَواهَر). ``keep``: letters, by index, whose mark says more (دُو is do, the ا of وَالْفَجْر silent);
    None keeps every ـُو, for the marks alone don't tell ū from o."""
    parsed = slots(form)
    if keep is None:
        keep = {i for i, (ch, _) in enumerate(parsed) if ch == "و"} | ({1} if SILENT.match(form) else set())
    for i in [i for i in range(len(parsed)) if i not in keep and _long(parsed, i)]:
        parsed[i - 1][1] = parsed[i - 1][1].replace(LONG[parsed[i][0]], "")
    return _render(parsed)


def full(form: str) -> str:
    """``house`` undone, to compare a reading with marks written any way."""
    parsed = slots(form)
    for i, (ch, _) in enumerate(parsed):
        if _long(parsed, i) and not VOWELS.intersection(parsed[i - 1][1]):
            parsed[i - 1][1] += LONG[ch]
    return _render(parsed)


def is_marked(form: str) -> bool:
    return any(ch in HARAKAT for ch in form)


def canonicalize(token: str) -> str:
    """One encoding per spelling: tatweel dropped, marks typed after a ZWNJ moved
    onto their letter, ۀ and hamza carriers as above, Arabic yeh and kaf folded,
    marks in Unicode canonical order and each once, edge ZWNJs dropped, vowel marks
    on آ dropped. Sukun, ة, hamza carriers, آ and ZWNJ are kept: folding them can
    merge two words, and so are ـِیْ and ـُوْ (see ``either``). Never empties a token."""
    out = token.replace(TATWEEL, "") or token
    out = MARKS_AFTER_CONTROL.sub(r"\2\1", out)
    for old, new in REWRITES:
        out = out.replace(old, new)
    out = MADDA.sub("", _render(slots(out.translate(FOLD))))
    return out.strip(ZWNJ + ZWJ) or out or token


def split_terminal(form: str) -> tuple[str, str]:
    """(lexical form, marks on the last letter). Persian has no word-final short
    vowel, so those are syntax. A one-letter word keeps its mark (وَ, وُ), as do
    a shadda, a hamza not on ه, the tanvin of اصلاً, and the sukun of ـِیْ and ـُوْ."""
    parsed = slots(form)
    if len(parsed) < 2:
        return form, ""
    letter, marks = parsed[-1]
    terminal = "".join(m for m in sorted(marks, key=unicodedata.combining) if m in TERMINAL
                       and (m != HAMZA or letter == HEH) and (m != FATHATAN or letter != "ا")
                       and (m != SUKUN or not EITHER.search(form, len(form) - 4)))
    if not terminal:
        return form, ""
    parsed[-1][1] = "".join(m for m in marks if m not in terminal)
    return _render(parsed), terminal


def either(form: str) -> tuple[str, str]:
    """ـِیْ and ـُوْ are ī and ū to some hands (وَزِیْر) and ey and ow to others (خُمِیْن): the form spelled each way."""
    return tuple(split_terminal(EITHER.sub(way, form))[0] for way in (r"\1", lambda m: FATHA + m[1][1:] + SUKUN))


@dataclass(frozen=True, slots=True)
class Reading:
    form: str
    count: int
    variants: int
    sources: dict[str, int] = field(default_factory=dict, hash=False)


def _vowelled(form: str) -> int:
    return sum(1 for _, marks in slots(form) if VOWELS.intersection(marks))


def _evidence(form: str, complete: bool) -> list[tuple[set, set, set]]:
    """Each letter's marks, those that say it is no long vowel, and the vowels it refuses.

    An unmarked ا, و or ی of a ``complete`` form is a long vowel or ends a diphthong,
    and refuses a short one, unless the next vowel may be written on it (بِیا, بِیَا).
    Editors also put a long vowel's mark on the letter itself: بوُد is بُود."""
    parsed, out = slots(form), []
    for i, (ch, marks) in enumerate(parsed):
        before, own = parsed[i - 1][1] if i else "", LONG.get(ch, "")
        same = set() if VOWELS.intersection(before) else {own}
        free = own not in before and i + 1 == len(parsed) or FATHA not in before and consonant(parsed, i)
        long = complete and own and not free and not VOWELS.intersection(marks)
        out.append((set(marks), set(marks) - same - {DAGGER if ch == "ا" else ""},
                    set(VOWELS - {SUKUN} - same) if long else set()))
    return out


def _differs(form: str, full: str) -> bool:
    """``form`` has another vowel than ``full`` before the ending, or a shadda ``full`` lacks."""
    pairs = [(set(a), set(b)) for (_, a), (_, b) in zip(slots(form.replace(FATHATAN, "")), slots(full)[:-1])]
    return any(a & VOWELS and b & VOWELS and a & VOWELS != b & VOWELS or SHADDA in a - b for a, b in pairs)


def _adverb(groups: list, base: tuple[Reading, ...]) -> str | None:
    """The full form of a bare tanvin (قبلاً) from its base word (قَبْل), if the few spellings that give
    it other vowels are under a fiftieth of it: the base's reading by its count and by how many of
    the word's own marked spellings differ from it, these under a root as most stand in Arabic."""
    spelt = [m for _, members in groups for m in members]
    home = next((members for _, members in groups if any(not is_marked(f.replace(FATHATAN, "")) for f, _ in members)), ())
    vowelled = [(f, c) for f, c in home if VOWELS.intersection(f.replace(FATHATAN, ""))]
    if not base or not sum(c for _, c in vowelled) * 50 < sum(c for f, c in home if not is_marked(f.replace(FATHATAN, ""))):
        return None
    full = max((r.count / (1 + sum(c for f, c in spelt if _differs(f, form))) ** .5, form)
               for r in base for form in [r.form + "ا" + FATHATAN])[1]
    return full if any(_differs(f.replace(SHADDA, ""), full) for f, _ in vowelled) else None


def _told(form: str, forms: dict[str, int]) -> str:
    """A form with ـِیْ or ـُوْ as most of the word's other forms have it, else long."""
    if not EITHER.search(form):
        return form
    ways = [(way, slots(way)) for way in either(form)]
    spots = [i for i, (_, marks) in enumerate(ways[0][1]) if marks != ways[1][1][i][1] and marks]
    others = [(slots(f), n) for f, n in forms.items() if not EITHER.search(f)]
    return max(ways, key=lambda way: sum(n for f, n in others if all(
        VOWELS.intersection(f[i][1]) == VOWELS.intersection(way[1][i][1]) for i in spots)))[0]


def readings_of(forms: dict[str, int], sources: dict[str, dict[str, int]] | None = None,
                complete=frozenset(), base: tuple[Reading, ...] = ()) -> tuple[Reading, ...]:
    """Marked forms of one skeleton grouped into readings.

    Forms writing different vowels on one letter never share a reading. The most
    vowelled forms come first and found the readings; a partial form joins one
    that already carries all its marks, else the first it does not contradict.
    ``complete`` forms come from a pronunciation and mark every short vowel: there
    بُود is not a partial بُوَد. A reading is shown as its most vowelled attested
    spelling that puts no short vowel on a long one, nor on a letter most of its
    spellings leave long (قَالُوا, not a stray قَالُوَا). A tanvin leads a
    pronounced plain ا only from ten times its count: editors always mark the one
    and seldom the other. ``base`` holds the readings of the word without its ا: a
    bare tanvin that only a few spellings give vowels has the base's (قَبْلاً, not قُبُلاً),
    and a reading said as the base is shown with the tanvin over two thirds of it carry.
    A form with ـِیْ or ـُوْ, which may be long or ey and ow, goes with the word's other forms.
    """
    if any(map(EITHER.search, forms)):
        told, given, forms = {f: _told(f, forms) for f in forms}, forms, Counter()
        for f, n in given.items():
            forms[told[f]] += n
        sources = {t: sum((Counter((sources or {}).get(f, {})) for f in given if told[f] == t), Counter()) for t in forms}
    groups = []
    for form, count in sorted(forms.items(), key=lambda kv: (-_vowelled(kv[0]), -len(kv[0]), -kv[1], kv[0])):
        parsed = _evidence(form, form in complete)
        fits = [g for g in groups if all((not (a & VOWELS and b & VOWELS) or a & VOWELS == b & VOWELS)
                                         and not (a_says & b_refuses or b_says & a_refuses)
                                         for (a, a_says, a_refuses), (b, b_says, b_refuses) in zip(parsed, g[0]))]
        chosen = next((g for g in fits if all(a <= b for (a, *_), (b, *_) in zip(parsed, g[0]))), fits[0] if fits else None)
        if chosen is None:
            groups.append((parsed, [(form, count)]))
            continue
        for a, b in zip(parsed, chosen[0]):
            for x, y in zip(a, b):
                y |= x
        chosen[1].append((form, count))
    full = _adverb(groups, base)
    if full:
        moved = [m for _, members in groups for m in members if not _differs(m[0], full)]
        groups = [(parsed, rest) for parsed, members in groups if (rest := [m for m in members if m not in moved])]
        groups.append((_evidence(full, False), moved))
    out = []
    for parsed, members in groups:
        long = Counter()
        for form, count in members:
            letters = slots(form)
            for i, (ch, marks) in enumerate(letters[1:], 1):
                if marks:
                    long[i] -= count
                elif LONG.get(ch, "-") in letters[i - 1][1] and not consonant(letters, i):
                    long[i] += count
        clean = lambda form: not any((VOWELS - {SUKUN} if long[i] > 0 else refuses).intersection(marks)
                                     for i, ((_, marks), (*_, refuses)) in enumerate(zip(slots(form), parsed)))
        shown = max(members, key=lambda fc: (clean(fc[0]), _vowelled(fc[0]), fc[1], fc[0]))[0]
        if full and members is groups[-1][1]:
            shown = full
        elif shown.endswith("ا") and not {FATHATAN, DAGGER, *"پچژگ"}.intersection(shown) \
                and base and not _differs(base[0].form, shown) \
                and 3 * sum(c for f, c in members if FATHATAN in f) > 2 * sum(c for _, c in members):
            shown += FATHATAN
        out.append(Reading(shown, sum(c for _, c in members), len(members),
                           dict(sum((Counter((sources or {}).get(f, {})) for f, _ in members), Counter()))))
    plain = any(f in complete and f.endswith(FATHA + "ا") for f in forms)
    weight = lambda r: r.count / 10 if plain and FATHATAN in r.form[-2:] else r.count
    return tuple(sorted(out, key=lambda r: (-weight(r), r.form)))


def housed(readings: tuple[Reading, ...], keep=lambda form: None) -> tuple[Reading, ...]:
    """The readings in the ``house`` spelling, those it makes one added up."""
    out = {}
    for r in readings:
        form = house(r.form, keep(r.form))
        old = out.get(form, Reading(form, 0, 0))
        out[form] = Reading(form, old.count + r.count, old.variants + r.variants, dict(Counter(old.sources) + Counter(r.sources)))
    return tuple(out.values())


@dataclass(frozen=True, slots=True)
class Entry:
    skeleton: str
    readings: tuple[Reading, ...]
    marked: int
    total: int
    ezafe: int

    @property
    def settled(self) -> bool:
        return len(self.readings) == 1

    def ambiguous(self, min_evidence: int = 1) -> bool:
        """Two readings attested ``min_evidence`` times or more each."""
        return sum(r.count >= min_evidence for r in self.readings) > 1


class Lexicon(MutableMapping):
    """Skeleton to Entry, for words with attested vowel or pronunciation evidence."""

    def __init__(self, *args, **kwargs):
        self._entries = dict(*args, **kwargs)
        self._get = self._entries.__getitem__

    def __getitem__(self, key):
        return self._get(key)

    def get(self, key, default=None):
        try:
            return self._get(key)
        except KeyError:
            return default

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __contains__(self, key):
        return key in self._entries

    def _mutable(self):
        if not isinstance(self._entries, dict):
            self._entries = dict(self.items())
            self._get = self._entries.__getitem__

    def __setitem__(self, key, value):
        self._mutable()
        self._entries[key] = value

    def __delitem__(self, key):
        self._mutable()
        del self._entries[key]

    def copy(self):
        return dict(self.items())

    def clear(self):
        self._entries = {}
        self._get = self._entries.__getitem__

    def popitem(self):
        self._mutable()
        return self._entries.popitem()

    @classmethod
    def fromkeys(cls, keys, value=None):
        return cls(dict.fromkeys(keys, value))

    def __repr__(self):
        return repr(dict(self.items()))

    def lookup(self, token: str) -> Entry | None:
        key = token if _PLAIN_WORD.fullmatch(token) else skeleton(split_terminal(canonicalize(fold(token)))[0])
        return self.get(key)

    def settled(self) -> list[Entry]:
        return [e for e in self.values() if e.settled]

    def ambiguous(self, min_evidence: int = 1) -> list[Entry]:
        return [e for e in self.values() if e.ambiguous(min_evidence)]

    @classmethod
    def load(cls, path: Path = DATA / "vowels-lexicon.tsv") -> Lexicon:
        from ._vowel_tables import PackedMap, cached

        def build():
            rows = PackedMap(marshal.loads)
            previous, pending, totals = None, [], ()

            def store(key):
                old = rows.get(key)
                records = old[0] + pending if old else pending
                rows.add(key, marshal.dumps((records, *totals)))

            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip() and not line.startswith("#"):
                        key, form, count, variants, *rest = line.rstrip("\n").split("\t")
                        if previous is not None and key != previous:
                            store(previous)
                            pending.clear()
                        previous = key
                        provenance = json.loads(rest[3]) if len(rest) > 3 else {}
                        pending.append((form, int(count), int(variants), provenance))
                        totals = tuple(map(int, rest[:3]))
            if previous is not None:
                store(previous)
            return rows

        rows = cached("vowels-lexicon", [path, __file__], build)
        lex = cls()
        lex._entries = rows

        @lru_cache(maxsize=2048)
        def entry(key):
            readings, marked, total, ezafe = rows[key]
            return Entry(key, tuple(Reading(*r) for r in readings), marked, total, ezafe)

        lex._get = entry
        return lex


@lru_cache(maxsize=1)
def lexicon() -> Lexicon:
    return Lexicon.load()


def choose(text: str, *, lexicon=None, context=None, profile="prose", metre=None):
    """Context readings and confidence. ``form`` is spelled as full ``mark`` spells
    it; ``readings`` are editorial with every sukun. ``lexicon`` augments trained
    candidates; untrained fallbacks have zero confidence. Verse accepts an explicit metre."""
    from dataclasses import replace
    from . import vowel_context as vc
    data = vc.model() if context is None else context
    return [replace(c, form=c.form and vc.spelling(c.word, c.form, data, lexicon),
                    readings=tuple(dict.fromkeys(map(editorial, c.readings))))
            for c in vc.choose(text, lexicon=lexicon, context=data, profile=profile, metre=metre)]


def mark(text: str, *, mode="minimal", threshold=None, ambiguity=None, lexicon=None,
         context=None, profile="prose", metre=None, ezafe=False) -> str:
    """Add confident vowels in ``minimal`` or ``full`` mode, plus ezāfe.

    ``ambiguity`` is the minimum minority-reading share for minimal mode;
    None uses the model's development-calibrated value. ``threshold=None`` uses
    the calibrated minimal threshold, or 0.9 for full mode. Existing text is kept.
    """
    from .vowel_context import mark
    return mark(text, mode=mode, threshold=threshold, ambiguity=ambiguity, lexicon=lexicon,
                context=context, profile=profile, metre=metre, ezafe=ezafe)


def attested(counts: dict[str, int]):
    """Per skeleton: canonical marked forms with counts, and the totals of all,
    marked and ezāfe-carrying attestations."""
    forms, total, marked, ezafe = {}, Counter(), Counter(), Counter()
    for token, count in counts.items():
        if not is_persian(token):
            continue
        lexical, terminal = split_terminal(canonicalize(token))
        if not (key := skeleton(lexical)):
            continue
        total[key] += count
        if any(TERMINAL[m].startswith("ezafe") for m in terminal):
            ezafe[key] += count
        if is_marked(lexical):
            forms.setdefault(key, Counter())[lexical] += count
            marked[key] += count
    return forms, total, marked, ezafe


def build_lexicon(counts: dict[str, int]) -> Lexicon:
    forms, total, marked, ezafe = attested(counts)
    return Lexicon({k: Entry(k, housed(readings_of(f)), marked[k], total[k], ezafe[k]) for k, f in forms.items()})


def measure(counts: dict[str, int], lex: Lexicon, min_evidence: int = 1) -> dict:
    """Running tokens whose skeleton is ambiguous, settled, or never marked."""
    ambiguous_keys = {e.skeleton for e in lex.ambiguous(min_evidence)}
    n = Counter()
    for token, count in counts.items():
        if is_persian(token) and (key := skeleton(split_terminal(canonicalize(token))[0])):
            n["tokens"] += count
            n["ambiguous" if key in ambiguous_keys else "settled" if key in lex else "unattested"] += count
    total, decided = n["tokens"], n["ambiguous"] + n["settled"]
    return {"tokens": total, "ambiguous": n["ambiguous"], "settled": n["settled"], "unattested": n["unattested"],
            **{f"{k}_share": round(n[k] / total if total else 0.0, 6) for k in ("ambiguous", "settled", "unattested")},
            "ambiguous_share_of_decided": round(n["ambiguous"] / decided if decided else 0.0, 6)}


def mark_census(counts: dict[str, int]) -> dict[str, int]:
    """Where the marks go: lexical, the ezāfe, or the other final-letter classes."""
    census = Counter()
    for token, count in counts.items():
        canonical = canonicalize(token)
        census["harakat_raw"] += sum(ch in HARAKAT for ch in token) * count
        census["harakat_canonical"] += sum(ch in HARAKAT for ch in canonical) * count
        lexical, terminal = split_terminal(canonical)
        for m in terminal:
            census[TERMINAL[m]] += count
            if m in HARAKAT:
                census["terminal_harakat"] += count
        census["lexical_harakat"] += sum(ch in HARAKAT for ch in lexical) * count
        census["heh_hamza"] += canonical.count(HEH + HAMZA) * count
    return dict(census)


def refusal_census(counts: dict[str, int], lex: Lexicon) -> dict[str, int]:
    """How many distinct words each refused merge would have collapsed."""
    forms = attested(counts)[0]
    initial_shadda = [c for f in forms.values() for form, c in f.items() if SHADDA in slots(form)[0][1]]
    sukun = 0
    for entry in lex.ambiguous():
        without = Counter()
        for form, count in forms[entry.skeleton].items():
            without[form.replace(SUKUN, "")] += count
        sukun += len(readings_of(without)) == 1
    census = {"initial_shadda_forms": len(initial_shadda), "initial_shadda_tokens": sum(initial_shadda),
              "sukun_deletion_would_merge_skeletons": sukun, "vowel_conflict_skeletons": len(lex.ambiguous())}
    for name, fold in REFUSED_FOLDS.items():
        table, merged = str.maketrans(fold), Counter()
        for key in lex:
            merged[key.translate(table)] += 1
        census[f"{name}_would_merge_skeletons"] = sum(n for n in merged.values() if n > 1)
    return census


def review_queue(lex: Lexicon) -> list[tuple[str, str, int, tuple[Reading, ...]]]:
    """(skeleton, reason, minority count, readings) for every unsettled skeleton."""
    items = []
    for e in lex.values():
        if e.settled:
            continue
        minority = e.readings[1].count
        parsed = [slots(r.form) for r in e.readings]
        if any(len(VOWELS.intersection(marks)) > 1 for p in parsed for _, marks in p):
            reason = "malformed_attestation"
        elif any(p and SHADDA in p[0][1] for p in parsed):
            reason = "impossible_initial_shadda"
        else:
            reason = "hapax_reading" if minority == 1 else "rare_reading" if minority < 5 else "attested_homograph"
        items.append((e.skeleton, reason, minority, e.readings))
    return sorted(items, key=lambda item: (-item[2], item[0]))


def derive(gold: Path):
    """The lexicon, review queue and report from ``ganjoor.poems`` written as JSON lines."""
    counts = Counter()
    with open(gold, encoding="utf-8") as f:
        for line in f:
            counts.update(tokens(json.loads(line)["text"]))
    before = {}
    for token in counts:
        if is_marked(token):
            before.setdefault(skeleton(token), set()).add(token)
    lex = build_lexicon(counts)
    queue = review_queue(lex)
    report = {
        "skeletons_multiply_marked_before": sum(len(f) > 1 for f in before.values()),
        "skeletons_with_a_reading": len(lex),
        "skeletons_settled": len(lex.settled()),
        "skeletons_ambiguous": len(lex.ambiguous()),
        "ambiguous_by_min_evidence": {n: len(lex.ambiguous(n)) for n in (1, 2, 3, 5, 10)},
        "review_queue": dict(Counter(reason for _, reason, _, _ in queue)),
        "refused": refusal_census(counts, lex),
        "marks": mark_census(counts),
        "running_text": measure(counts, lex),
        "ambiguous_share_by_min_evidence": {n: measure(counts, lex, n)["ambiguous_share"] for n in (1, 2, 3, 5, 10)},
    }
    return lex, queue, report


def write(lex: Lexicon, queue, report: dict, data: Path = DATA) -> None:
    provenance = [f"# source: {SNAPSHOT}", "# split: all poems; nothing here is scored on held-out text",
                  f"# derived: {date.today().isoformat()}"]
    header = [
        "# Persian vowel readings: each consonant skeleton and the vocalizations editors",
        "# wrote on it, after canonicalizing the marks and removing those on the last letter.",
        "# reading: the most vowelled spelling of a group of forms that never write different",
        "# vowels on one letter. count: its attestations; variants: spellings merged into it;",
        "# marked, total, ezafe: the skeleton's marked, all and ezāfe-carrying attestations.",
        "# A skeleton nobody marked is absent: unknown, not unambiguous.",
        *provenance,
        *(f"# {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in report.items()),
        "# skeleton\treading\tcount\tvariants\tmarked\ttotal\tezafe\tsources_json",
    ]
    rows = [f"{e.skeleton}\t{r.form}\t{r.count}\t{r.variants}\t{e.marked}\t{e.total}\t{e.ezafe}\t{json.dumps(r.sources, ensure_ascii=False, sort_keys=True)}"
            for e in sorted(lex.values(), key=lambda e: e.skeleton) for r in e.readings]
    (data / "vowels-lexicon.tsv").write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    header = [
        "# Skeletons with more than one reading, the most attested second reading first.",
        "# malformed_attestation: a letter carries two vowels. impossible_initial_shadda: a",
        "# reading has shadda on the first letter. hapax_reading, rare_reading: the second",
        "# reading is attested once, or two to four times. attested_homograph: five or more.",
        *provenance,
        "# skeleton\treason\tminority\treadings",
    ]
    rows = [f"{k}\t{reason}\t{minority}\t" + " / ".join(f"{r.form}={r.count}" for r in readings)
            for k, reason, minority, readings in queue]
    (data / "vowels-review.tsv").write_text("\n".join(header + rows) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Prediction:
    form: str | None
    probability: float
    known: bool
    sources: dict[str, int] = field(default_factory=dict)


def lookup(word: str) -> tuple[Reading, ...]:
    """Readings in count order, with per-source counts (not population frequencies)."""
    entry = lexicon().lookup(word)
    return entry.readings if entry else ()


@lru_cache(maxsize=1)
def source_info() -> dict:
    """Source licences, registers and build statistics."""
    return json.loads((DATA / "vowels-sources.json").read_text(encoding="utf-8"))["sources"]


@lru_cache(maxsize=1)
def _model() -> dict:
    import gzip
    from ._vowel_tables import load_letters
    with gzip.open(DATA / "vowels-model.json.gz", "rt", encoding="utf-8") as f:
        return load_letters(f)


def letter_context(word: str, i: int, radius: int) -> str:
    padded = "^" * radius + word + "$" * radius
    return padded[i:i + 2 * radius + 1]


def predict_unknown(word: str, model: dict) -> tuple[str, float]:
    """Back-off letter contexts; probability is calibrated on unseen headwords."""
    if len(word) < 2 or not valid_word(word):
        return word, 0.0
    parsed, confidence = [], 1.0
    for i, ch in enumerate(word):
        if i == len(word) - 1 or ch == ZWNJ:
            parsed.append([ch, ""])
            continue
        counts = {}
        for radius in (2, 1, 0):
            counts = model["contexts"].get(letter_context(word, i, radius), {})
            if sum(counts.values()) >= model["support"]:
                break
        if not counts:
            return word, 0.0
        label = max(counts, key=lambda k: (counts[k], k))
        confidence *= (counts[label] + 0.5) / (sum(counts.values()) + 0.5 * len(model["labels"]))
        parsed.append([ch, label])
    form = house(canonicalize(_render(parsed)))
    calibration = model.get("calibration")
    if calibration:
        confidence = calibration[min(9, int(confidence * 10))]
    return form, confidence


def valid_word(word: str) -> bool:
    letters = "بپتطثسصجچحهخدذزضظرژشغقفکگلمناآویعءئأإؤة"
    return bool(word) and len(word) <= 40 and all(
        ch in letters or (ch == ZWNJ and 0 < i < len(word) - 1
                          and word[i - 1] in letters and word[i + 1] in letters)
        for i, ch in enumerate(word))


def best(word: str, min_probability: float = 0.8) -> Prediction:
    """Commonest attested reading, or an abstaining letter-context prediction.

    Known probability is its share of pooled evidence, not calibrated speech
    accuracy. Unknown probability is dev exact-match accuracy in its score bin.
    ``form=None`` means the probability is below the requested threshold.
    """
    if not 0 <= min_probability <= 1:
        raise ValueError("min_probability must be between zero and one")
    if word.startswith((ZWNJ, ZWJ)) or word.endswith((ZWNJ, ZWJ)) or ZWJ in word:
        return Prediction(None, 0.0, False)
    key = skeleton(split_terminal(canonicalize(fold(word)))[0])
    if not valid_word(key):
        return Prediction(None, 0.0, False)
    entry = lexicon().lookup(word)
    if entry:
        top = entry.readings[0]
        p = top.count / sum(r.count for r in entry.readings)
        return Prediction(top.form if p >= min_probability else None, p, True, dict(top.sources))
    form, p = predict_unknown(key, _model())
    return Prediction(form if p >= min_probability and p > 0 else None, p, False)
