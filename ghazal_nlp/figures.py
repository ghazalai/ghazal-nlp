"""صنایع بدیع, and the figures of بیان and معانی: what a verse shows by its letters,
sounds, rhyme and word order, and by words that go with a figure.

``find`` takes a poem's hemistichs, two to a couplet, and names the figures it
sees, the words each rests on and how sure it is; ``form`` names the verse form
by its rhyme scheme. تضاد and مراعات نظیر are seen only in listed words. Figures
that need the meaning of a word (ایهام, a metaphor in one word) are not looked for,
and finding nothing is not a verdict that the verse is plain.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path

from . import arabic, aruz, language, verb, vowels
from .rhyme import key, rhyme_of

DATA = Path(__file__).parent / "data"
WORD = re.compile(r"[^\s،؛؟!?.,:;«»\"'()\[\]…–—-]+")
ZWNJ = "\u200c"
EZAFE = re.compile("ۀ|ه(?:ٔ|\u200cی$)")
DOTLESS = str.maketrans("بپتثجچحخدذرزژسشصضطظعغکگ", "ٮٮٮٮححححددرررسسصصططعع" + "کک")
SOUND = str.maketrans("ثصذضظطحغ", "سسزززتهق")
ENDINGS = "تر ترم ترین هایی های هایم هایت هایش ها انی ان ام ات اش ایم اید اند ای یم ید ند ین یی ست م ت ش ی ن ا".split()
PAST = ("", "م", "ی", "یم", "ید", "ند", "ن", "ه", "ار", "ست", "هام", "های", "هایم", "هاید", "هاند", "هاست")
PRESENT = ("", "م", "ی", "د", "یم", "ید", "ند", "ا", "اد", "ان", "نده", "ش")
NOUNS = frozenset("بند بندی تاب تابی پیچ پیچی باز بازی بازان بار باری".split())
PREFIX = (("نمی", "َِی"), ("می", "ِی"), ("بی", "-ی"), ("ب", "ِ"), ("ن", "َ"))
PREVERBS = ("بر", "در", "فرو", "باز", "وا", "فرا")
BEFORE = ("", "ب", "بی", "ن", "نی", "م", "می", "نمی", "مین", "همی")
FUNCTION = frozenset(map(key, """از به با بر در تا را که چه و یا ای هم نه نی این آن وی او من تو ما شما خود خویش هر همه هیچ
 چون چو چنین چنان چنانکه همچو همچون اگر گر ار ور وگر مگر اما لیک ولی ولیک لیکن ولیکن پس پیش بی جز بجز زان زین کان کاین کین وان
 وین ازان ازین بدان بدین بدو درو برو کز کزو ازو زو وز ز است هست نیست بود شد شود باشد باد کن کند بهر برای سوی اندر درون برون بیرون
 اندرون کجا کی کو کای همی می نمی هنوز اکنون کنون اینجا آنجا آنکه اینکه هرکه هرچه آنچه یک یکی دو سه مرا ترا تورا ایشان دگر دیگر بس
 بسی چند چندان چندین نیز زیر زبر روی میان کس کسی دان آنان اینان اینت آنت آری بلی کرا
 لا الا الّا اله ست تست ره شه مه گه باز یارب آنک آنکس بدینسان ها های""".split()))
PARTS = frozenset("می نمی همی بی هم به نا ها های تر ترین ای ام اند است و".split())
LIGHT = frozenset("کردن شدن بودن داشتن".split())
DOUBLETS = {x: y for x, y in (d.split() for d in (
    "اشتر شتر", "افغان فغان", "افسانه فسانه", "افتاد فتاد", "افسوس فسوس", "افسون فسون", "آوا آواز", "استاره ستاره",
    "خرابه خراب", "استاد ستاد", "قضاء قضا", "چهار چار", "دوستر دوست", "پنهان نهان", "گونه گون", "کاسه کاس", "مجموعه مجموع"))}


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    key: str
    line: int
    start: int
    end: int
    place: int


@dataclass(frozen=True, slots=True)
class Finding:
    figure: str
    words: tuple[str, ...]
    at: tuple[tuple[int, int, int], ...]
    confidence: float


@lru_cache(maxsize=1)
def table() -> dict[str, tuple[float, str]]:
    """Each figure's confidence, the share of its findings in classical verse that were real when read, and its definition."""
    rows = (DATA / "figures.tsv").read_text(encoding="utf-8").splitlines()
    return {name: (float(sure), what) for name, sure, what in (r.split("\t") for r in rows if r and not r.startswith("#"))}


def words(lines: list[str]) -> list[list[Word]]:
    """Each line's words with their letters, an ezāfe after ه left out, and their place in the line."""
    out = []
    for i, line in enumerate(lines):
        found = [(m, k) for m in WORD.finditer(line) if (k := key(EZAFE.sub("ه", m[0])))]
        out.append([Word(m[0].strip(ZWNJ), k, i, m.start(), m.end(), n) for n, (m, k) in enumerate(found)])
    return out


def joined(ws: list[Word]) -> list[Word]:
    """The words with a verb's ending typed apart put back on it: رفته اید is one word, and its اید is not آید."""
    out: list[Word] = []
    for w in ws:
        if out and w.text in ("ام", "ایم", "اید", "اند") and out[-1].key[-1] == "ه" and acts(out[-1].key):
            p = out.pop()
            w = Word(p.text + ZWNJ + w.text, p.key + w.key, p.line, p.start, w.end, p.place)
        out.append(w)
    return out


@lru_cache(maxsize=65536)
def stems(word: str) -> frozenset[str]:
    out = {word, re.sub("ا(?=ه)", "", word), re.sub("خا?مو?ش", "خمش", word), word.replace("گوهر", "گهر")}
    for _ in range(2):
        out |= {w[:-len(e)] for w in out for e in ENDINGS if w.endswith(e) and len(w) - len(e) > 1}
    out |= {w[len(p):] for w in out for p in ("ب", "بی", "نا", "می", "هم", "تو") if w.startswith(p) and len(w) - len(p) > 1}
    out |= {w[1:] for w in out if len(w) > 3 and w[0] in "وز" or w[:2] in ("کا", "نا")}
    return frozenset(out | {DOUBLETS[w] for w in out if w in DOUBLETS})


@lru_cache(maxsize=1)
def verbs() -> dict[tuple[str, str], set[str]]:
    """The verbs a stem and an ending can belong to."""
    out: dict[tuple[str, str], set[str]] = {}
    for v in verb.analyzer().stems.verbs:
        for some, endings in ((v.past, PAST), (v.present, PRESENT)):
            for stem in map(key, some):
                for form in (stem, "ی" + stem) if stem[:1] == "ا" else (stem,):
                    for e in endings:
                        out.setdefault((form, e), set()).add(v.infinitive)
    return out


@lru_cache(maxsize=65536)
def lemmas(word: str) -> frozenset[str]:
    """The verbs the word can be a form of."""
    cuts = [(word[len(p):len(word) - len(e)], e) for p in BEFORE for e in {*PAST, *PRESENT}
            if word.startswith(p) and word.endswith(e) and len(word) - len(p) - len(e) > 1]
    return frozenset(x for cut in cuts for x in verbs().get(cut, ()))


@lru_cache(maxsize=65536)
def acts(word: str) -> frozenset[str]:
    """The verbs the word can be a form of, a preverb joined to it or not (بربندیم), less the readings that verse seldom means."""
    out = lemmas(word) or frozenset(v for p in PREVERBS if word.startswith(p) and len(word) > len(p) + 2 for v in lemmas(word[len(p):]))
    if word.removeprefix("بی") in NOUNS:
        return frozenset()
    return out - {rare for common, rare in (("کردن", "کندن"), ("شدن", "شستن")) if common in out and "وی" not in word}


@lru_cache(maxsize=65536)
def kin(a: str, b: str) -> bool:
    """The two are forms or spellings of one word."""
    long, brief = sorted((a, b), key=len, reverse=True)
    cut = lambda w, s: w[len(s):] if w.startswith(s) else None
    if any(len(s) > 2 or s in (a, b) or cut(a, s) in ENDINGS and cut(b, s) in ENDINGS
           for s in stems(a) & stems(b) if {(cut(w, s) or "")[:2] for w in (a, b)} != {"ان", "ین"}):
        return True
    return bool(lemmas(a) & lemmas(b)) or long == brief + "ه" and brief.endswith("ان") and brief != "دیوان"


def rasm(word: str) -> str:
    """The word's shape without its dots."""
    return "".join("ٮ" if c in "نی" and i < len(word) - 1 else "ٯ" if c in "فق" and i < len(word) - 1 else c
                   for i, c in enumerate(word.translate(DOTLESS)))


def sound(word: str) -> str:
    word = re.sub("خوا(?=[^یصطت])", "خا", re.sub("خوی(?=ش)", "خی", word))
    return ("ا" + word[1:] if word[0] == "ع" else word).translate(SOUND)


@lru_cache(maxsize=65536)
def voiced(text: str) -> str | None:
    """The vowels of the word's commonest reading, one sign a letter, a dash where there is none."""
    form = vowels.best(text, 0.5).form if vowels.valid_word(text) else None
    return "".join(next((m for m in marks if m in aruz.VOWELS), c if c in "اوی" else "-")
                   for c, marks in vowels.slots(vowels.editorial(form).replace("آ", "ا"))) if form else None


@lru_cache(maxsize=65536)
def cuts(word: str) -> frozenset[str]:
    """The endings the word can have as a form of the verbs it is likely to be of."""
    bare = [word[len(p):] for p in (*BEFORE, *PREVERBS) if word.startswith(p)]
    return frozenset(w[i:] for w in bare for i in range(max(1, len(w) - 4), len(w) + 1) if verbs().get((w[:i], w[i:]), set()) & acts(word))


@lru_cache(maxsize=65536)
def heard(text: str) -> str | None:
    """voiced, for a word the lexicon knows only without its prefix too, and with the vowel a verb's ending has."""
    text = text.replace("خویش", "خیش")
    signs = voiced(text) or voiced(re.sub("[\u064b-\u0652]", "", text)) or next((v + rest for p, v in PREFIX if text.startswith(p) and len(text) > len(p) + 2
                                  and (rest := voiced(text[len(p):].strip(ZWNJ)))), None)
    end = max(cuts(key(text)) & {"د", "ند", "م"}, key=len, default="")
    return signs[:-len(end) - 1] + "َ" + signs[-len(end):] if signs and end and len(signs) > len(end) + 1 else signs


@lru_cache(maxsize=65536)
def weight(text: str) -> str:
    """The word's measure by itself, its letters moving (M) or still (Q); the places of its long vowels where the short ones are not known."""
    signs, k = heard(text), key(text)
    if not signs:
        return re.sub("[^اوی]", "-", k)
    if len(signs) == len(k):
        for m in reversed(list(re.finditer("خو(?=[ادر]|یش|ش(?!ه))", k))):
            signs = signs[:m.start()] + ("-" if k[m.end()] in "ای" else "ُ") + signs[m.end():]
    nxt = signs[1:] + " "
    return "".join("M" if c in aruz.VOWELS or n in "اوی" and c == "-" or n == "ا" and c in "وی" else "Q" for c, n in zip(signs, nxt))


def even(a: Word, b: Word) -> bool:
    """The two words have one measure."""
    p, q = weight(a.text), weight(b.text)
    return p == q if ("M" in p) == ("M" in q) else re.sub("[^اوی]", "-", a.key) == re.sub("[^اوی]", "-", b.key)


def rhymed(a: Word, b: Word) -> bool:
    """The two words rhyme by more than an ending and by no conflict of vowels."""
    x, y = a.key, b.key
    n = next((i for i in range(min(len(x), len(y))) if x[-i - 1] != y[-i - 1]), min(len(x), len(y)))
    tail = x[len(x) - n:]
    if not tail or x == y:
        return False
    if tail in ENDINGS or tail in ("د", "ه", "ود", "اد"):
        return tail in ("ا", "ان", "ین", "ام", "اد", "ود") and not all(w[:-n] in known() for w in (x, y))
    before = {x[-n - 1:-n], y[-n - 1:-n]}
    if not set(tail) & set("اوی") and before <= set("اوی") or n == 2 and tail[1] == "ی" and "ا" in before:
        return False
    p, q = voiced(a.text), voiced(b.text)
    if not p or not q:
        return n > 1
    long = max(tail.rfind(c) for c in "اوی")
    if long >= 0:
        core = len(tail) - long
        return re.sub("^[اوی]", "-", p[-core - 1:-1]) == re.sub("^[اوی]", "-", q[-core - 1:-1])
    core = 1 + (tail[-1] == "ه")
    return p[-core - 1:-1] == q[-core - 1:-1] and (n > core or p[-core - 1] != "-")


@lru_cache(maxsize=65536)
def closed(text: str) -> bool:
    """One reading of the word in ten or more has no vowel before its last letter: ببر is بَبْر and بِبَر."""
    entry = vowels.lexicon().lookup(text)
    counts = [(aruz.SUKUN in vowels.slots(vowels.editorial(r.form))[-2], r.count) for r in entry.readings] if entry else []
    return 10 * sum(n for shut, n in counts if shut) > sum(n for _, n in counts)


@lru_cache(maxsize=1)
def known() -> frozenset[str]:
    return frozenset(key(w) for w in vowels.lexicon())


@lru_cache(maxsize=65536)
def roots(word: str) -> frozenset[str]:
    """The three or more consonants a derived word may be built on."""
    if word.endswith("ست"):
        return frozenset()
    bare = re.sub("[اوی]", "", word)
    out = {bare}
    if len(bare) > 3:
        out |= {bare[1:]} if word[0] in "مت" and bare[-1] != "ه" else set()
        out |= {bare[:-1]} if bare[-1] in "هت" else set()
        out |= {bare[2:]} if word[:2] in ("مت", "مس") and len(bare) > 4 else set()
        out |= {bare[0] + bare[2:]} if bare[1] == "ت" and word[0] in "ام" else set()
    return frozenset(r for r in out if len(r) > 2 and len(set(r)) > 1)


def likeness(a: Word, b: Word) -> str:
    """The kind of جناس two different words make, or nothing."""
    x, y = sorted((a.key, b.key), key=len)
    if x == y or x in FUNCTION or y in FUNCTION or len(x) < 2 or kin(x, y):
        return ""
    if sound(x) == sound(y):
        p, q = ([c for c in v[:-1] if c in aruz.VOWELS] if v else None for v in (voiced(a.text), voiced(b.text)))
        return "جناس لفظ" if p == q is not None else ""
    more = len(y) - len(x)
    if roots(x) & roots(y) and y != x + "ه" and x[:2] != "بی" != y[:2] \
            and not any(verb.analyzer().analyze(w.text).readings for w in (a, b)):
        return "اشتقاق"
    if not more and len(x) > 2:
        if x == y[::-1]:
            return "قلب کل"
        if sorted(x) == sorted(y):
            return "قلب بعض"
    if not more and rasm(x) == rasm(y):
        return "جناس خط"
    off = [i for i in range(len(x)) if x[i] != y[i]]
    if not more and len(off) == 1 and len(x) > 2:
        if off[0] < len(x) - 1:
            p, q = voiced(a.text), voiced(b.text)
            return "جناس لاحق" if (not p or not q or p == q) and not {x[off[0]], y[off[0]]} & set("اوی") else ""
        return "" if (x[:-1], "د") in verbs() or any(w[-1] in "متشیان" and w[:-1] in known() for w in (x, y)) else "جناس مطرف"
    if more == 1 and (len(x) > 2 or a.line == b.line) and {a.text[0], b.text[0]} != {"آ", "ا"}:
        if y.startswith(x):
            return "جناس مذیل" if y in known() and (y[-1] != "و" or y == "سرو") else ""
        return "جناس زاید" if any(y[:i] + y[i + 1:] == x for i in range(len(y))) else ""
    return ""


def clash(a: str, b: str) -> bool:
    """One spelling written with other vowels, or with a letter doubled: خَلق and خُلق، قَدَر and قَدَّر."""
    marks = [[set(m) & {*vowels.VOWELS, aruz.SHADDA} for _, m in vowels.slots(t)[:-1]] for t in (a, b)]
    return len(marks[0]) == len(marks[1]) and any(p & vowels.VOWELS and q & vowels.VOWELS and p != q for p, q in zip(*marks))


def compound(a: list[Word], b: list[Word]) -> list[tuple[Word, ...]]:
    """جناس مرکب: the letters of one word, or of two, come again across two."""
    single = [(w.key, (w,)) for w in a + b]
    double = [(p.key + q.key, (p, q)) for x in (a, b) for p, q in zip(x, x[1:]) if len(q.key) > 1 and not {p.key, q.key} & PARTS]
    alefs = lambda ws: sum(w.text.count("آ") for w in ws)
    before = lambda ws: next((w for x in (a, b) for w in x if w.line == ws[0].line and w.place == ws[0].place - 1), None)
    out = []
    for (k, p), (m, q) in combinations(single + double, 2):
        if k != m or len(q) < 2 or p[0] in q or p[0].key in FUNCTION or p[0].key == q[0].key:
            continue
        x, y = before(p), before(q)
        closing = {p[-1], q[-1]} == {a[-1], b[-1]} and x and y and x.key != y.key
        if alefs(p) != alefs(q) or closing and (x.key[-1] != y.key[-1] or {x.key, y.key} <= FUNCTION):
            out.append((*p, *q))
    return out


# Letters with dots, and letters that are not joined to the next. A last ی is written with dots or without.
POINTED = frozenset("بپتثجچخذزژشضظغفقنی")
LOOSE = frozenset("ادذرزژو")


def lettered(ws: list[Word]):
    """(figure, words) for a couplet all of whose letters are of one class, or take turns."""
    dots = [[None if c == "ی" and i == len(w.key) - 1 else c in POINTED for i, c in enumerate(w.key)] for w in ws]
    row = [d for w, word in zip(ws, dots) for d in (word[:1] if w.key == "به" else word)]
    turns = lambda xs: all(None in (x, y) or x != y for x, y in zip(xs, xs[1:]))
    inside = {c in LOOSE for w in ws for c in w.key[:-1]}
    solid = [next((d for d in word if d is not None), None) for word in dots]
    for name, fits in (("حذف", not any(row)), ("منقّط", False not in row), ("رقطا", turns(row)), ("مقطّع", inside == {True}), ("موصّل", inside == {False}),
                       ("خیفا", turns(solid) and all(d in (None, one) for one, word in zip(solid, dots) for d in word))):
        if fits and len(row) > 24:
            yield name, tuple(ws)


def mirrored(ws: list[Word]):
    """(figure, words) for a line that reads the same from its end, by letters or by words, or closes on its first word turned round."""
    keys = [w.key for w in ws]
    text = "".join("ب" if k == "به" else k for k in keys)
    if len(text) > 9 and text == text[::-1]:
        yield "قلب مستوی", tuple(ws)
    if len(set(keys)) > 2 and keys == keys[::-1]:
        yield "عکس مستوفی", tuple(ws)
    for n in (1, 2):
        if len(keys) > n + 1 and len(keys[0]) > 2 and keys[0] not in FUNCTION and "".join(keys[-n:]) == keys[0][::-1] != keys[0]:
            yield "قلب جناحین", (ws[0], *ws[-n:])


def placed(a: list[Word], b: list[Word]):
    """(figure, words) for words said again, by their place in the couplet."""
    n = 0
    while n < min(len(a), len(b)) - 1 and a[-n - 1].key == b[-n - 1].key:
        n += 1
    full = lambda w: len(w.key) > 1 and w.key not in FUNCTION | PARTS and not lemmas(w.key) & LIGHT
    x, y, end = a[:len(a) - n - 1], b[:len(b) - n - 1], b[-n - 1]
    for k in dict.fromkeys(w.key for w in x if full(w)):
        if back := next((w for w in y if w.key == k), None):
            yield "تعطّف", (next(w for w in x if w.key == k), back)
    if full(end):
        for p in x[1:]:
            if p.key == end.key:
                yield "تصدیر الحشو", (p, end)
        if len(y) > 1 and y[0].key == end.key:
            yield "تصدیر الطرفین", (y[0], end)
    hits = [(p, q) for p in a for q in b if p.key == q.key and full(p)]
    if turned := {w for (p, s), (q, r) in combinations(hits, 2) if p.key != q.key and (p.place - q.place) * (s.place - r.place) < 0 for w in (p, q, r, s)}:
        yield "عکس و تبدیل", tuple(sorted(turned, key=lambda w: (w.line, w.place)))
    for ws in (a, b):
        bare = lambda w: w.key.removeprefix("بی")
        for p, q, r, s in combinations([w for w in ws if full(w)], 4):
            if bare(p) == bare(s) != bare(q) == bare(r):
                yield "عکس و تبدیل", (p, q, r, s)
    for ws, other in ((a, b), (b, a)):
        told = [w for w in ws[:len(ws) - n] if w.key not in ("و", "در")]
        if len(told) > 2 and len({w.key for w in told}) == 1 and full(told[0]) and sum(w.key in ("و", "در", "اندر") for w in other) > 1:
            yield "تطریز", tuple(told)
        for p, w, q in zip(ws, ws[1:], ws[2:len(ws) - n - 1]):
            if w.key == "و" and full(p) and full(q) and not q.key.endswith(("تر", "گان", "وار")) \
                    and not kin(p.key, q.key) and not person(p.text) and rhymed(p, q) \
                    and not ((voiced(p.text) or "--")[-2] in aruz.VOWELS and (closed(p.text) or closed(q.text))):
                yield "ازدواج", (p, q)
        said = [w for w in ws if w.key != "و"]
        first, ends = said[::2], said[1::2]
        if len(first) == len(ends) > 3 and not any(person(w.text) or w.key in FUNCTION - {"چه"} for w in first) \
                and (len({w.key for w in ends}) == 1 or all(person(w.text) or (w.key, "") in verbs() and w.key not in FUNCTION for w in ends)):
            yield "تفویف", tuple(said)


def measures(a: list[Word], b: list[Word], lines: list[str]):
    """The patterns both hemistichs fit, cheapest first, each with the weights of every word in it."""
    first, second = ({r.pattern: r for r in aruz.scanner().readings(lines[x[0].line])} for x in (a, b))
    costs = {p: first[p].licences + second[p].licences for p in sorted(first.keys() & second.keys())}
    for pattern in sorted(costs, key=costs.get):
        if costs[pattern] > min(costs.values()) + 2:
            return
        out = []
        for r, ws in ((first[pattern], a), (second[pattern], b)):
            weights = [""] * max(len(ws), r.syllables[-1].word + 1)
            for s in r.syllables:
                weights[max(s.word - (not s.letters), 0)] += s.weights
            out.append(weights)
        if [len(w) for w in out] == [len(a), len(b)]:
            yield pattern, *out


def balance(a: list[Word], b: list[Word], measured) -> tuple[str, tuple[Word, ...]] | None:
    """ترصیع or موازنه: the hemistichs answer each other word by word."""
    _, x, y = measured
    if len(a) != len(b):
        return None
    rows = [(p, q, u == v or i == len(a) - 1) for i, (p, q, u, v) in enumerate(zip(a, b, x, y))]
    told = [(p, q) for p, q, fits in rows if fits and p.key != q.key]
    missed = sum(not fits for *_, fits in rows)
    if len(told) < 3 or missed > (len(a) > 5):
        return None
    held = tuple(w for pair in zip(*told) for w in pair)
    if sum(p.key[-1] == q.key[-1] for p, q in told) >= max(3, len(told) + missed - 1):
        return "ترصیع", held
    return ("موازنه", held) if len(a) > 3 and any(p.key == q.key for p, q, _ in rows[:-1]) else None


def halves(a: list[Word], b: list[Word], measured, least: int = 12) -> list[list[Word]] | None:
    """The four halves of a couplet whose metre of ``least`` syllables or more turns in the middle."""
    pattern, *weights = measured
    n = len(pattern) // 2
    if len(pattern) < least or len(pattern) % 2 or pattern[1:n - 1] != pattern[n + 1:-1]:
        return None
    out = []
    for ws, each in zip((a, b), weights):
        at = next((i for i in range(1, len(ws)) if len("".join(each[:i])) == n), None)
        if at is None:
            return None
        out += [ws[:at], ws[at:]]
    return out


def shared(groups: list[list[Word]], loose: bool = False) -> tuple[int, list[Word]] | None:
    """How many words of radif the groups end in, and the rhyme word of each before it; ``loose`` lets
    a radif stand on any last letter in common."""
    if not all(groups):
        return None
    n = 0
    while all(len(g) > n + 1 for g in groups) and len({g[-n - 1].key for g in groups}) == 1:
        n += 1
    found = [g[-n - 1] for g in groups]
    return (n, found) if all(loose and n and p.key[-1] == q.key[-1] or rhymed(p, q) for p, q in combinations(found, 2)) else None


# How often a content word of classical verse begins with a sound.
RATE = dict(ب=.093, د=.092, م=.074, ن=.069, س=.066, خ=.057, گ=.048, ک=.047, ر=.039, ت=.039, ش=.037, ج=.037, ه=.036, ز=.03,
            پ=.028, ق=.027, ف=.018, چ=.017, ل=.012)
CHANCE = 5e-4


def echo(ws: list[Word]) -> tuple[Word, ...] | None:
    """The words that begin with one sound, where there are far more of them than chance gives."""
    kept: list[Word] = []
    for w in ws:
        if len(w.key) > 1 and w.key not in FUNCTION and not any(w.key == k.key or kin(w.key, k.key) for k in kept):
            kept.append(w)
    n, best = len(kept), (CHANCE, None)
    for c, p in RATE.items():
        held = tuple(w for w in kept if w.key[0].translate(SOUND) == c and not (c in "بنم" and lemmas(w.key)))
        chance = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(len(held), n + 1))
        if len(held) > 3 and chance < best[0]:
            best = chance, held
    return best[1]


ENDS = "(?:ی|م|ت|ش|ها|های|هایم|هایت|هایش|مان|تان|شان|ست)?"
BEING = frozenset("است هست نیست بود باشد باد شد شود کند".split())
GAP = "(?: (?!/)[^;]*;)*?"
SLOTS = {",": " ,;", "^": "(?:^|(?<= /;))", "$": "(?= /;|$)", "…": GAP, "//": "(?: [^;]*;)*?", "..": "(?: [^;/123]*;)*?", "+": "(?: [^;/]*;)",
         "!": "( [^;]*!;)", "%": "( (?!ن?می|همی|خوا|(?:خرد|جود|باد|مرد|شد)=|[^;]*(?:~بودن|~شدن|ست=))[^;=]*[دت]=[^;]*3!?;)"}


def slot(s: str) -> str:
    """One slot of data/figure-words.tsv as an expression over the cells of a couplet."""
    if s in SLOTS:
        return SLOTS[s]
    kind = re.match("~~|[-~*/]?", s)[0]
    one = "|".join(w if "~" in kind else key(w) for w in s[len(kind):].rstrip("*").split("|"))
    if kind == "-":
        return f"(?:{SLOTS['^']}|(?! (?:/|(?:{one})=)) [^;]*;)"
    if kind == "/":
        return f"(?! (?:{one})=)"
    if kind == "*":
        return f"( [^;=]*(?:{one})=[^;]*;)"
    if kind:
        return f"( [^;]*~(?:{one})(?=[~123!;])[^;]*{'3!?' if len(kind) > 1 else ''};)"
    return f"( (?:{one}){ENDS if s[-1] == '*' else ''}=[^;]*;)"


@lru_cache(maxsize=1)
def patterns() -> tuple[dict[str, frozenset[str]], list[tuple[str, re.Pattern]]]:
    """The word lists of data/figure-words.tsv, and its patterns."""
    named, out = {}, []
    for row in (DATA / "figure-words.tsv").read_text(encoding="utf-8").splitlines():
        if row and row[0] != "#":
            name, rest = row.split("\t")
            if name[0] == "=":
                named[name[1:]] = rest.split()
                continue
            rest = re.sub("{(.*?)}", lambda m: "|".join(named[m[1]]), rest)
            gap = " // " if " && " in rest else " … "
            out += [(name, re.compile("".join(map(slot, gap.join(order).split())))) for order in permutations(re.split(" &&? ", rest))]
    return {n: frozenset(map(key, ws)) for n, ws in named.items()}, out


@lru_cache(maxsize=65536)
def person(text: str) -> str:
    """The persons a finite verb can be in, 123, with ! where it is negated; nothing for other words."""
    k = key(text)
    if k in FUNCTION and k not in BEING or k == "میدانش":
        return ""
    seen = [r for r in verb.analyzer().analyze(text).readings if r.person]
    if k[:2] == "نا" and k != "نای" and lemmas("ا" + k[2:]) & {"آمدن", "آوردن"}:
        return person("آ" + k[2:]) + "!"
    if not seen and (k in ("گفتا", "نبد", "نتوان", "هست") or lemmas(k) and re.match("(ن?می|همی|ب).*[^نا]$", k)):
        return {"م": "1", "ی": "2"}.get(k[-1], "3") + "!" * (k[0] == "ن")
    if len(k) > 4 and k.endswith("ست") and k not in known():
        return "3"
    return "".join(sorted({str(r.person) for r in seen})) + "!" * (bool(seen) and all(r.polarity == "neg" for r in seen))


def worded(a: list[Word], b: list[Word], lines: list[str]):
    """(figure, words) for the patterns of data/figure-words.tsv. A couplet is written in cells, " letters=~verb3!;" for a
    word, " ,;" for a stop between two words and " /;" between the hemistichs."""
    held, text = [], ""
    for ws in (a, b):
        for before, w in zip([None, *ws], ws):
            if before and re.search("[^\\s\u200c]", lines[w.line][before.end:w.start]):
                held, text = held + [None], text + " ,;"
            held.append(w)
            text += f" {w.key}={''.join('~' + v for v in sorted(acts(w.key)) if w.key not in FUNCTION)}{person(w.text)};"
        held, text = held + [None], text + " /;"
    text = text[:-3]
    for name, pattern in patterns()[1]:
        for m in pattern.finditer(text):
            ws = tuple(held[text.count(";", 0, m.start(i))] for i in range(1, pattern.groups + 1))
            if name != "ایجاز قصر" or len({w.key for w in ws[::2]}) == 3:
                yield name, ws


SURE = frozenset("همچو همچون بسان چونان چنانچون بمانند ماننده همانند بکردار".split())
SHAPE = frozenset("سان کردار مثال مانند مثل شکل".split())
LIKEWISE = ("وار", "صفت", "اسا", "سان")
WHO = frozenset("من تو او ما شما ایشان خود منی تویی توئی اویی مایی مائی ماییم مائیم توام منم منت خویش خودی".split())
TAKES = frozenset("دیدن شنیدن یافتن گرفتن بردن آوردن کشیدن نهادن زدن چیدن گشادن گشودن افکندن انداختن خوردن بستن ریختن دادن خواستن جستن".split())
DOES = TAKES | {"کردن", "گفتن", "نوشتن", "ورزیدن", "رسیدن"}
IF = frozenset("اگر گر ار ور".split())
RESEMBLE = frozenset("ماند مانی مانم".split())
TURNS = frozenset("شدن گشتن گردیدن آمدن".split())


def base(word: str, *lists: str) -> str:
    """The word of these lists that this is, or is a form of."""
    cut = (word[:-len(e)] for e in ("ی", "م", "ت", "ش", "ها", "های", "ان", "یی") if word.endswith(e) and (len(word) - len(e) > 2 or e == "ی"))
    return next((w for w in (word, *cut) if any(w in patterns()[0][n] for n in lists)), "")


def similes(ws: list[Word], second: bool = False) -> list[tuple[Word | None, tuple[Word, ...], Word]]:
    """(the word before, the words of likeness, what the thing is likened to) for each simile of a line, the second of a couplet or not."""
    image = lambda k: base(k, "image", "story", "unreal")
    bare = lambda w: w.key[:-2] if w.key.endswith("ست") and len(w.key) > 4 else w.key
    noun = lambda k: image(k) or k not in FUNCTION and k != "خالی" and base(k, "thing", "side", "soft")
    other = lambda w: noun(w.key) or bare(w) not in FUNCTION | WHO and not acts(w.key) and not acts(w.key[:-1]) and not person(bare(w))
    out = []
    for i, w in enumerate(ws):
        if any(w.key.endswith(e) and len(w.key) > len(e) + 2 and image(w.key[:-len(e)]) for e in LIKEWISE):
            out.append((ws[i - 1] if i else None, (), w))
        elif w.key in LIKEWISE and i and image(ws[i - 1].key):
            out.append((ws[i - 2] if i > 1 else None, (w,), ws[i - 1]))
        two = w.key in SHAPE and i > 0 and ws[i - 1].key in ("به", "بر")
        if w.key == "مثل" and i and ws[i - 1].key in ("به", "این", "ان"):
            continue
        j = i + 1 + (i + 1 < len(ws) and ws[i + 1].key in ("ان", "این", "یکی", "یک", "دو", "صد", "ی"))
        if j >= len(ws) or not (two or w.key in SURE | {"مثل", "مانند", "چو", "چون"}):
            continue
        before, thing = ws[i - two - 1] if i > two else None, ws[j]
        if w.key not in ("چو", "چون"):
            if not (noun(thing.key) if w.key in ("شکل", "مثال", "مثل", "مانند") else other(thing)):
                continue
        else:
            act = next((x for x in ws[j + 1:] if person(x.text)), None)
            does = acts(act.key) if act else set()
            tenor = before and before.key not in FUNCTION - WHO and not person(before.text)
            if person(thing.text) and image(thing.key) != thing.key or thing.key[:-2] in WHO | {"دگر"}:
                continue
            if not act:
                if not (other(thing) if tenor or second else noun(thing.key)):
                    continue
            elif not (tenor and (base(before.key, "side") and image(thing.key) or act.key in ("است", "اند") and other(thing))):
                if not noun(thing.key) or does & (TAKES if image(thing.key) else DOES) or any(v.endswith("اندن") and v != "ماندن" for v in does):
                    continue
                if "3" in person(act.text) and not tenor or act is ws[j + 1] and does & TURNS:
                    continue
        out.append((before, (ws[i - 1], w) if two else (w,), thing))
    return out


def related(a: list[Word], b: list[Word]):
    """(figure, words) for words of one field, of one kind or against each other."""
    for name in patterns()[0]:
        if name[0] == "+":
            held: list[Word] = []
            for w in a + b:
                if base(w.key, name) and not any(kin(w.key, k.key) for k in held):
                    held.append(w)
            if len(held) > (1 if name == "+colour" else 2):
                yield "تدبیج" if name == "+colour" else "مراعات نظیر", tuple(held)
    for p, q in combinations([w for w in a + b if person(w.text)], 2):
        no = [w.key[0] in "نم" and person(w.text)[-1] == "!" for w in (p, q)]
        if no[0] != no[1] and (q if no[0] else p).key[0] != "ن" and acts(p.key) & acts(q.key) - LIGHT:
            yield "تضاد", (p, q)
    noun = lambda w: w.key not in FUNCTION and not person(w.text)
    for ws in (a, b):
        for n in (1, 2):
            step = n + 1
            for i in range(len(ws) - 4 * n - 2):
                run = ws[i:i + 4 * n + 3]
                if all((w.key == "و") == (j % step == n) for j, w in enumerate(run)) and all(noun(w) for w in run if w.key != "و"):
                    yield "اعداد", tuple(w for w in run if w.key != "و")
                    break


def likened(a: list[Word], b: list[Word]):
    """(figure, words) for the kinds of simile that show by form."""
    found = similes(a) + similes(b, True)
    for _, like, thing in found:
        held = tuple(sorted((*like, thing), key=lambda w: w.place))
        yield "تشبیه مرسل", held
        for name, of in (("تشبیه تلمیحی", "story"), ("تشبیه وهمی", "unreal")):
            if base(thing.key, of):
                yield name, held
    for (p, like, x), (q, more, y) in zip(found, found[1:]):
        if not q or not like or not more or x.key[:3] == y.key[:3]:
            continue
        near = b if x.line == b[0].line else a
        if x.line == y.line and (q is x or q.key in ("و", "یا", "گاه", "گه", "گهی")) and not any(person(w.text) for w in near[x.place + 1:q.place]):
            yield "تشبیه جمع", (*like, x, *more, y)
        elif p and base(p.key, "image") and base(p.key, "image") == base(y.key, "image") and base(q.key, "image") == base(x.key, "image"):
            yield "تشبیه معکوس", (p, *like, x, q, *more, y)
        elif p and base(p.key, "side") and base(q.key, "side") and len({w.key for w in (p, q, x, y)}) == 4 and (x.line == y.line or p.place == q.place):
            yield "تشبیه مفروق", (p, *like, x, q, *more, y)
    for ws in (a, b):
        for v, w, x, y in zip([None, *ws], ws, ws[1:], ws[2:]):
            if x.key in IF and (of := base(y.key, "looks")) and of in (base(w.key, "looks"), w.key in RESEMBLE and v and base(v.key, "looks")) \
                    and (w.key != of or v and v.key in ("چو", "چون", "همچو")):
                yield "تشبیه مشروط", (v, w, x, y) if w.key in RESEMBLE else (w, x, y)


def couplet(a: list[Word], b: list[Word], lines: list[str]):
    """(figure, words) for all that two hemistichs show together."""
    end = shared([a, b], loose=True)
    radif = end[0] if end else 0
    body = a[:len(a) - radif] + b[:len(b) - radif]
    if radif:
        yield "ردیف", tuple(a[-radif:] + b[-radif:])
    if end:
        inner = [x[:len(x) - radif - 1] for x in (a, b)]
        if all(inner) and inner[0][-1].key == inner[1][-1].key and inner[0][-1].key not in FUNCTION - {"تو", "من", "ما"}:
            yield "حاجب", (inner[0][-1], inner[1][-1])
        (p, q), two = end[1], shared(inner)
        if two and two[0] < 2 and rhymed(p, q):
            x, y = two[1]
            if not {x.key, y.key} & FUNCTION and x.key != p.key and not kin(x.key, y.key) and not kin(p.key, q.key):
                yield "ذوقافیتین", (x, p, y, q)
    for p, q in combinations(body, 2):
        kind = likeness(p, q)
        if kind and (kind != "جناس لاحق" or p.line == q.line and q.place - p.place < 4):
            yield kind, (p, q)
    for p, q in combinations(a + b, 2):
        if p.key == q.key and p.key not in FUNCTION and clash(p.text, q.text):
            yield "جناس ناقص", (p, q)
    for x in (a[:len(a) - radif], b[:len(b) - radif]):
        p, q = x[-2:] if len(x) > 1 else (x[0], x[0])
        if len(q.key) > 1 and q.key not in FUNCTION and p.key.endswith(q.key) \
                and p.key[:-len(q.key)] not in {*BEFORE, "ز", "و", "ال", "در", "بر"}:
            yield "جناس مکرر", (p, q)
    for ws in compound(a[:len(a) - radif] or a, b[:len(b) - radif] or b):
        yield "جناس مرکب", ws
    for k, n in Counter(w.key for w in body).items():
        if n > 2 and k not in FUNCTION and not lemmas(k) & LIGHT:
            yield "تکرار", tuple(w for w in body if w.key == k)
    for x in (a, b):
        for p, q in zip(x, x[1:]):
            if p.key == q.key and p.key not in FUNCTION:
                yield "تکرار", (p, q)
    if a[0].key == b[-1].key and a[0].key not in FUNCTION:
        yield "رد العجز علی الصدر", (a[0], b[-1])
    if a[-1].key == b[0].key and b[0].key not in FUNCTION:
        yield "رد الصدر علی العجز", (a[-1], b[0])
    x, y = [w.key for w in a], [w.key for w in b]
    same = Counter(x) & Counter(y)
    twice = [k for k in dict.fromkeys(x) if k in same and k not in FUNCTION]
    if same.total() >= .75 * max(len(x), len(y)) and [k for k in dict.fromkeys(y) if k in twice] != twice:
        yield "طرد و عکس", tuple(a + b)
    yield from lettered(a + b)
    for ws in (a, b, a + b):
        yield from mirrored(ws)
    whole = joined(a), joined(b)
    yield from placed(*whole)
    said = list(worded(*whole, lines))
    wide = "تعمیم" in dict(said)
    yield from (x for x in said if not wide or x[0] != "قصر")
    yield from related(*whole)
    against = sorted({ws for name, ws in said if name == "تضاد" and ws[0].line != ws[1].line}, key=lambda ws: ws[0].place)
    facing = len(a) == len(b) and [ws for ws in against if ws[0].place == ws[1].place]
    if len({w for ws in against for w in ws}) > 5 or facing and len({w for ws in facing for w in ws}) > 3:
        yield "مقابله", tuple(w for ws in against for w in ws)
    yield from likened(a, b)
    if heard := echo(body):
        yield "واج‌آرایی", heard
    for ws, other in ((a, b), (b, a)):
        mine, theirs = lines[ws[0].line], lines[other[0].line]
        if language.line(mine) == "ar" and all(arabic.mask(mine)) and language.odds(theirs)[1] < 0:
            yield "ملمع", tuple(ws)
    measured = list(measures(a, b, lines))
    if balanced := [found for m in measured if (found := balance(a, b, m))]:
        yield max(balanced, key=lambda f: (f[0] == "ترصیع", len(f[1])))
    for m in measured:
        if (parts := halves(a, b, m)) and (found := shared(parts[:3])):
            yield "مسجع", tuple(found[1])
            for p, q in zip(found[1], found[1][1:]):
                yield "سجع متوازی" if even(p, q) else "سجع مطرف", (p, q)
            break
    for parts in filter(None, (halves(a, b, m) for m in measured)):
        if len({len(p) for p in parts}) == 1 and any(len({p[i].key for p in parts}) == 1 for i in range(len(parts[0]))):
            yield "تفویف", tuple(w for p in parts for w in p)
            break
    for m in measured:
        if (parts := halves(a, b, m, 10)) and (x := shared(parts[:2])) and (y := shared(parts[2:])) \
                and not shared(parts[::2]) and not any(p.key in FUNCTION or q.key in FUNCTION or kin(p.key, q.key) for p, q in (x[1], y[1], (x[1][0], y[1][0]))):
            yield "تشطیر", (*x[1], *y[1])
            break


def poem(ws: list[list[Word]], lines: list[str]):
    """(figure, words) for what shows only from couplet to couplet."""
    pairs = list(zip(ws[::2], ws[1::2]))
    for (_, b), (a, _) in zip(pairs, pairs[1:]):
        if b[-1].key == a[0].key and a[0].key not in FUNCTION:
            yield "رد الصدر علی العجز", (b[-1], a[0])
    first, last = pairs[0], pairs[-1]
    if opening := shared(list(first)):
        n, (p, q) = opening
        x, y = first[0][-n - 1:], pairs[1][1][-n - 1:]
        if [w.key for w in x] == [w.key for w in y] and not p.key.endswith(q.key) and not q.key.endswith(p.key):
            yield "رد القافیه", (x[0], y[0])
    letters = "".join(w.key for x in ws for w in x)
    if len(letters) > 90 and "ا" not in letters:
        yield "حذف", tuple(w for x in first for w in x)
    for p in first:
        for q in last:
            if len(p) > 2 and [w.key for w in p] == [w.key for w in q]:
                yield "رد المطلع", tuple(p + q)
    r = rhyme_of([lines[x[0].line] for x in ws], tuple(range(1, len(ws), 2)), 0)
    radif = len(r.radif.split())
    if len(r.letters) > 1:
        for a, _ in pairs[1:]:
            if "".join(w.key for w in a).endswith(r.letters):
                yield "تصریع", tuple(a[-radif - 1:])
    if len(pairs) < 4:
        for k in sorted(set.intersection(*({w.key for w in x[:-radif - 1]} for x in ws))):
            if k not in FUNCTION and not lemmas(k) & LIGHT:
                yield "التزام", tuple(w for x in ws for w in x if w.key == k)
        return
    ends = {w.key: w for _, b in pairs for w in b[-radif - 1:][:1]}
    inner = [" ".join(w.text for w in b[:-radif - 1]) for _, b in pairs]
    two = rhyme_of(inner, tuple(range(len(inner))), 0) if all(inner) else None
    if two and all(two.words) and len(two.qafiya) > 1 and len(set(two.words)) > 2 and len(two.radif.split()) < 2:
        yield "ذوقافیتین", tuple(b[-radif - 1 - k] for _, b in pairs for k in (1 + len(two.radif.split()), 0))
    if len(ends) > 4 and re.fullmatch(".?ا[^او][^اویهنمتشد]", r.qafiya) and not r.qafiya.endswith("تر"):
        yield "اعنات", tuple(ends.values())
    fixed = {i for i in range(1, 8) for n in Counter(b[-i].key for _, b in pairs if len(b) >= i).values() if n > len(pairs) / 2}
    free = [{w.key for w in a} | {w.key for i, w in enumerate(reversed(b), 1) if i not in fixed} for a, b in pairs]
    for k in sorted(set.intersection(*free)):
        if k not in FUNCTION and not lemmas(k) & LIGHT:
            yield "التزام", tuple(w for x in ws for w in x if w.key == k)


def find(text: str | list[str]) -> list[Finding]:
    """Every figure seen in the hemistichs of a poem or of one couplet."""
    lines = text.splitlines() if isinstance(text, str) else list(text)
    ws = [w for w in words(lines) if w]
    seen = [x for a, b in zip(ws[::2], ws[1::2]) for x in couplet(a, b, lines)]
    if len(ws) > 3:
        seen += poem(ws, lines)
    out = {}
    for figure, held in seen:
        if figure in table():
            out.setdefault((figure, held[0].line, frozenset(w.key for w in held)), Finding(
                figure, tuple(w.text for w in held), tuple((w.line, w.start, w.end) for w in held), table()[figure][0]))
    return list(out.values())


# The sizes of a band of مسمط, in hemistichs.
BANDS = {3: "مسمط مثلث", 4: "مسمط مربع", 5: "مسمط مخمس", 6: "مسمط مسدس", 7: "مسمط مسبع"}


def form(text: str | list[str]) -> str | None:
    """The form a whole poem's rhymes make, or nothing where they don't settle it."""
    lines = [x for x in (text.splitlines() if isinstance(text, str) else text) if words([x])[0]]
    n = len(lines)
    if n < 4:
        return None
    fits = lambda at, slack=0.0: not rhyme_of(lines, tuple(at), slack).abstention
    whole = ["".join(w.key for w in ws) for ws in words(lines)]
    if n % 2 == 0 and all(len(tail) < .7 * len(main) for main, tail in zip(whole[::2], whole[1::2])):
        return "مستزاد"
    own = [fits((i, i + 1)) for i in range(0, n - 1, 2)]
    evens = rhyme_of(lines, tuple(range(1, n, 2)), .1 if n > 8 else 0)
    one = not evens.abstention and n - 1 not in evens.off
    opened = own[0] and fits((0, 1, 3))
    if n % 2 == 0 and one:
        if n == 4:
            metres = " ".join(aruz.scan_poem("\n".join(lines)).metres) if opened else ""
            return "رباعی" if aruz.RUBAI in metres else "دوبیتی" if "دوبیتی" in metres else None if opened else "قطعه"
        if opened:
            return "غزل" if 10 <= n < 30 else "قصیده" if n >= 40 else "غزل یا قصیده" if n >= 30 else None
        return "قطعه"
    if n % 2 == 0 and sum(own) >= .9 * len(own) and len(own) > 2:
        return "مثنوی"
    pairs = list(zip(whole[::2], whole[1::2]))
    again = [i for i, p in enumerate(pairs) if pairs.count(p) > 1]
    if n % 2 == 0 and again and again[1] - again[0] > 2:
        return "ترجیع‌بند"
    for size, name in BANDS.items():
        bands = [range(i, i + size) for i in range(0, n, size)]
        if n % size == 0 and len(bands) > 1 and fits([b[-1] for b in bands], .1) \
                and sum(fits(b[:-1]) for b in bands) >= .9 * len(bands) and not fits([b[0] for b in bands], .1):
            return name
    if n % 2:
        return None
    start, bands = 0, 0
    for i in range(3, len(own)):
        band = rhyme_of(lines, tuple(range(2 * start + 1, 2 * i, 2)), .1) if i - start > 2 else None
        if band and not band.abstention and own[i] and not whole[2 * i + 1].endswith(band.letters):
            start, bands = i + 1, bands + 1
    return "ترکیب‌بند" if bands > 1 and start == len(own) else None
