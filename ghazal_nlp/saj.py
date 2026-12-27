"""سجع: clauses of prose that answer each other, their last words alike in rhyme letter, in measure or in both.

``find`` takes prose and gives the paired words and the kind: سجع متوازی (one rhyme letter, one measure), سجع مطرف
(one rhyme letter), سجع متوازن (one measure), and ترصیع and موازنه where the clauses answer word by word. A clause
ends at a stop, before و and at a verb that another verb follows. The kinds in a couplet of verse whose halves rhyme
come from figures.find. Any text has a chance rhyme now and then (modern prose, one sentence in 120), so in a long text
a pair far from every other is left out. It misses about four in ten: on 80 sentences of the Golestan marked before the run it
found 20 of 34 and marked none of the rest.
"""

from __future__ import annotations

import re

from .aruz import VOWELS
from .figures import BEING, FUNCTION, LIGHT, ZWNJ, Finding, Word, acts, cuts, even, heard, kin, known, person, rhymed, table, words
from .rhyme import key

REST = re.compile("[،؛:;,.؟?!…]")
STOP = re.compile(r"[.؟?!…](?!\d)")
LETTERS = re.compile("[ء-ي\u064b-\u0655\u0670-\u06d3\u200c]+")
OWN = "هایشان هایمان هایتان هایش هایم هایت های ها شان مان تان گان ان ات ام م ش ی".split()
PERSONS = "یدم یم ید ین ند ن م ی د ه".split()
MODAL = {"توانستن", "بایستن", "خواستن"}
BECOME = LIGHT | {"گشتن", "گردیدن", "آمدن"}
SPARE = FUNCTION - set("تو من ما پیش بیش پس بس خویش دگر دیگر درون برون میان کس روی".split())
APART = 120


def chimes(a: str, b: str, x: str = "", y: str = "") -> int:
    """How surely two words share the rhyme letter and what stands before it, behind an ending or not: 2 with a long vowel in it, 1, or 0."""
    whole, x, y = not x, x or key(a), y or key(b)
    n = next((i for i in range(min(len(x), len(y))) if x[-i - 1] != y[-i - 1]), min(len(x), len(y)))
    if x == y or not n:
        return 0
    p, q, tail = heard(a), heard(b), x[len(x) - n:]
    full = lambda t: 1 + bool(set(t) & set("اوی"))
    stems = [w[:-n] in known() and len(w) - n > 2 for w in (x, y)]
    vowel = lambda i: bool(p and q) and min(len(p), len(q)) >= i and p[-i] == q[-i] and p[-i] in VOWELS
    if whole:
        if not (LETTERS.fullmatch(a) and LETTERS.fullmatch(b)) or kin(x, y) or acts(x) & acts(y) or tail[:3] == "یست" and max(len(x), len(y)) > 4 or tail[-3:] == "شان" and n < 5 \
                or n == min(len(x), len(y)) > 1 and max(x, y, key=len)[:-n] in known() and not acts(x) \
                or ZWNJ in a and ZWNJ in b and a.split(ZWNJ)[-1] == b.split(ZWNJ)[-1]:
            return 0
        said = [bool(person(w)) or k[-1] == "ن" and bool(acts(k)) for w, k in ((a, x), (b, y))]
        if any(said):
            end = min(cuts(x) & cuts(y), key=len, default=None) if all(said) else None
            end = next((e for e in PERSONS if tail.endswith(e)), "") if end is None else end
            return full(tail[:n - len(end)]) if n - len(end) > 1 else int(n - len(end) == 1 and vowel(n + 1))
        if tail in ("یم", "ید", "ین", "ود", "ام", "اد", "یر", "یش", "یده"):
            return 2 * (not any(stems))
        for e in OWN:
            if tail.endswith(e) and {x[:-len(e)], y[:-len(e)]} <= known() and min(len(x), len(y)) - len(e) > 2:
                return chimes(a[:-len(e)].strip(ZWNJ), b[:-len(e)].strip(ZWNJ), x[:-len(e)], y[:-len(e)])
    if tail == "ان":
        return 2 * (max(len(x), len(y)) < 6 and not any(stems))
    if tail in ("ات", "ست"):
        return int(max(len(x), len(y)) < 5)
    if tail == "ت":
        return int(vowel(2) and {x, y} <= known())
    if n > 3:
        return full(tail)
    if n == 2 and not set(tail) & set("اوی") and p and q and min(len(p), len(q)) > 2 and (p[-3], q[-3]) != ("-", "-"):
        return int(p[-3] == q[-3])
    return full(tail) if tail[-1] not in "ایو" and rhymed(Word(a, x, 0, 0, 0, 0), Word(b, y, 0, 0, 0, 0)) else 0


def clauses(ws: list[Word], line: str) -> list[list[list[Word]]]:
    """The sentences of a line of prose, each as its clauses."""
    out, now = [[]], []
    gaps = [line[w.end:x.start] for w, x in zip(ws, ws[1:])] + ["."]
    for i, w in enumerate(ws):
        if w.key == "و" and not now:
            continue
        now.append(w)
        cut = REST.search(gaps[i]) or len(now) > 1 and ws[i + 1].key == "و"
        if not cut and person(w.text) and not acts(w.key) & MODAL:
            end = next(j for j in range(i + 1, len(ws)) if ws[j].key == "و" or REST.search(gaps[j]))
            cut = ws[i + 1].key == "که" or not person(ws[i + 1].text) and any(person(x.text) for x in ws[i + 1:end + 1])
        if cut:
            out[-1].append(now)
            now = []
        if STOP.search(gaps[i]):
            out.append([])
    return out


def ends(a: list[Word], b: list[Word]):
    """Two clauses up to the words they are matched on: their last, or what stands before the words they repeat, before
    a verb that only one of them says, or before two verbs that say little. And whether one verb serves both."""
    p, q = (bool(person(x[-1].text)) for x in (a, b))
    n = 0
    while n < min(len(a), len(b)) - 1 and (a[-n - 1].key == b[-n - 1].key or all(person(x[-n - 1].text) for x in (a, b)) and acts(a[-n - 1].key) & acts(b[-n - 1].key)):
        n += 1
    yield a[:len(a) - n], b[:len(b) - n], False
    if not n and p != q and len(a) > p and len(b) > q:
        yield a[:len(a) - p], b[:len(b) - q], True
    if not n and p and q and min(len(a), len(b)) > 1 and (len(a) == len(b) or all(x[-1].key in BEING or acts(x[-1].key) & BECOME for x in (a, b))):
        yield a[:-1], b[:-1], False


def answer(a: list[Word], b: list[Word], near: bool) -> tuple[str, list[tuple[Word, Word]], bool] | None:
    """The figure two clauses make, its pairs of words, and whether it can stand without another beside it."""
    for a, b, one in ends(a, b):
        p, q = a[-1], b[-1]
        said = [not re.search("(?:ه|[دت]ن)$", w.key) and bool(person(w.text)) or w.key.endswith("ند") for w in (p, q)]
        long, off = max(len(a), len(b)), abs(len(a) - len(b))
        if {p.key, q.key} & SPARE or said[0] != said[1]:
            continue
        same, rhyme = even(p, q), chimes(p.text, q.text)
        if min(len(a), len(b)) == 1 and not (rhyme and same and long == 1 or rhyme == 2 and said[0]):
            continue
        told = [(x, y) for x, y in zip(a, b) if x.key != y.key] if not off else []
        if len(told) > 1 and all(even(x, y) and not {x.key, y.key} & FUNCTION for x, y in told):
            if all(x.key[-1] == y.key[-1] for x, y in told):
                return "ترصیع", told, True
            if len(told) > 2:
                return "موازنه", told, True
        shared = one and near and rhyme == 2
        if rhyme and long < 13 and (off < 5 or shared):
            close = long < 10 and off < 4 and (same and (rhyme == 2 or off < 2) or rhyme == 2 and (off < 3 or said[0]))
            return "سجع متوازی" if same else "سجع مطرف", [(p, q)], shared or close or long < 7 and off < 2
        before = list(zip(a[-2::-1], b[-2::-1]))[:2]
        if same and p.key != q.key and long < 8 and off < 3 and len(p.key) > 2 and not said[0] and before \
                and (before[0][0].key == before[0][1].key or len(before) > 1 and all(even(x, y) for x, y in before)):
            last = [re.sub("(?:ها|ی|ه)$", "", w.key)[-1:] for w in (p, q)]
            return "سجع متوازی" if last[0] == last[1] else "سجع متوازن", [(p, q)], False
    return None


def find(text: str) -> list[Finding]:
    """Every pair of clauses in the prose that answer each other, in the order they are read."""
    lines, seen, n = text.splitlines(), [], 0
    for ws in filter(None, words(lines)):
        for sentence in clauses(ws, lines[ws[0].line]):
            for i, a in enumerate(sentence):
                for j, b in enumerate(sentence[i + 1:i + 3]):
                    if not re.search(r"\d", lines[a[0].line][a[0].start:b[-1].end]) and (got := answer(a, b, not j)):
                        seen.append((n + a[-1].place, *got))
            n += bool(sentence)
        n += len(ws)
    kept = [x for x in seen if (x[3] or any(y is not x and abs(y[0] - x[0]) < 40 for y in seen))
            and (n < APART or any(y is not x and abs(y[0] - x[0]) < APART for y in seen))]
    return [Finding(f, tuple(w.text for w in held), tuple((w.line, w.start, w.end) for w in held), table()[f][0])
            for _, f, told, _ in kept for held in [[w for pair in zip(*told) for w in pair]]]
