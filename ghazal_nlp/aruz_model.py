"""How likely each reading of a line is, and so its metre, how sure that is, or why there is none.

The scanner (``aruz``) offers at each letter the syllables the writing admits.
Here every such choice has a probability, learned from Ganjoor's labelled
poems: which syllable a word takes at each of its letters (a word not seen is
read by words spelled like it), whether an ezāfe glide follows a word, and how
often a long fills two shorts. A line's mass in a metre is the probability of
its readings in that metre. ``Reader.read`` answers with one metre, two, or a
refusal and its reason, at a chosen rate of wrong answers; ``Reader.poem``
reads a poem's lines together.
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ._vowel_tables import PackedMap, cached
from .aruz import (CAESURA, COST, EBDAL, EZAFE, EZAFE_LONG, FINAL, GLIDE, LONG, OVERLONG, TASHDID, WASL, WRITTEN_EZAFE,
                   WRITTEN_GEMINATION, Devices, Marks, ScriptError, Syllable, Trie, _glide, _moves, _pattern_slots,
                   _word_spans, device_names, hemistichs, prepare, scanner)

DATA = Path(__file__).parent / "data"
POINTS = {2: 0.918, 1: 0.974}  # wrong answers in 100 -> the threshold that keeps to them
ALPHA = {"0": 1.0, "2": 2.0, "3": 3.0, "4": 5.0, "g0": 2.0, "g1": 3.0, "g2": 5.0}
LICENCE = 2.0  # what a licence costs where nothing is counted, in nats
GLIDES = {"0": 0.75, "u": 0.2, "-": 0.04, "m": 0.01}
EBDAL_RATE, INITIAL_RATE = 0.03, 0.1
SHAPE = {c: c for c in "اآویهن^"}
POWER, PRIOR = 0.7, 0.2
VERSE = (3.4943426905991037, 0.6070687790771658, 0.718675542265799)
TOP, CUT, FLOOR = 15, 1e-5, math.log(1e-5)
DEVICES, MARKS = Devices(), Marks()


@dataclass(frozen=True, slots=True)
class Answer:
    metres: tuple[str, ...]
    reason: str | None
    confidence: float
    verse: float
    shares: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class Poem:
    metre: str | None
    lead: float
    lines: tuple[tuple[str, Answer], ...]


def _row(raw):
    n = len(raw) // 5
    return struct.unpack(f"<{n}B{n}f", raw)


def table(path: Path = DATA / "aruz-model.tsv.gz") -> tuple[tuple[str, ...], PackedMap]:
    """The outcomes, and each context's counts: outcome numbers, then counts."""
    def build():
        events, packed = {}, PackedMap(_row)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for row in f:
                if not row.startswith("#"):
                    ctx, *rest = row.rstrip("\n").split("\t")
                    ids = [events.setdefault(e, len(events)) for e in rest[::2]]
                    packed.add(ctx, struct.pack(f"<{len(ids)}B{len(ids)}f", *ids, *map(float, rest[1::2])))
        return tuple(events), packed

    return cached("aruz-model", [path, __file__], build)


def _canon(dev):
    if dev & WRITTEN_EZAFE:
        dev = dev & ~WRITTEN_EZAFE | EZAFE
    if dev & WRITTEN_GEMINATION:
        dev = dev & ~WRITTEN_GEMINATION | TASHDID
    return dev & ~FINAL


def _shape(s):
    return "".join(SHAPE.get(c, "C") for c in s)


def _next_class(words, wid):
    if wid + 1 >= len(words):
        return "$"
    w, x = words[wid], words[wid + 1]
    if x == "و":
        return "و"
    if x in ("است", "ست"):
        return "است"
    if x[0] == "آ":
        return "آ"
    if x[0] == "ا":
        if w in WASL and x[:2] == "ال":
            return "ال"
        return "ای" if len(x) > 1 and x[1] in "وی" else "ا"
    return "و+" if x[0] == "و" and len(x) > 1 else "C"


def _prefixes(trie):
    out, stack = [""] * len(trie.children), [0]
    while stack:
        node = stack.pop()
        for ch, child in trie.children[node].items():
            out[child] = out[node] + (ch if ch != CAESURA else "")
            stack.append(child)
    return out


class Reader:
    def __init__(self, events, counts, inventory):
        self.index, self.counts, self.inventory = {e: i for i, e in enumerate(events)}, counts, inventory
        self.trie = inventory.caesura_trie
        self.pre = _prefixes(self.trie)
        self.initial = self._rate(("i|",), INITIAL_RATE)

    def _smooth(self, ctxs, keys, p):
        keys = [self.index.get(k) for k in keys]
        for ctx in reversed(ctxs):
            row = self.counts.get(ctx)
            if row:
                n = len(row) // 2
                d, a, total = dict(zip(row[:n], row[n:])), ALPHA[ctx.split("|", 1)[0]], sum(row[n:])
                p = [(d.get(k, 0.0) + a * q) / (total + a) for k, q in zip(keys, p)]
        s = sum(p)
        return [x / s for x in p]

    def _rate(self, ctxs, p):
        use, opp = self.index.get("use"), self.index.get("opp")
        for ctx in ctxs:
            row = self.counts.get(ctx)
            if row:
                n = len(row) // 2
                d = dict(zip(row[:n], row[n:]))
                p = (d.get(use, 0.0) + 5 * p) / (d.get(opp, 0.0) + 5)
        return min(p, 1.0)

    @lru_cache(maxsize=4096)
    def _ebdal(self, pattern):
        return self._rate((f"e1|{min(len(pattern) - 2, 4) // 2}", f"e0|{pattern}"), EBDAL_RATE)

    @lru_cache(maxsize=65536)
    def _ezafe(self, word):
        return dict(zip("0u-m", self._smooth([f"g0|{word}", f"g1|{word[-2:]}", f"g2|{word[-1]}"], "0u-m", list(GLIDES.values()))))

    def _offered(self, skel, i, start):
        """(weights, next, devices, probability) of each syllable at letter ``i``."""
        wid = skel.word[i]
        w, moves = skel.words[wid], list(dict.fromkeys(_moves(skel, i, DEVICES)))
        if not moves:
            return []
        n, o, nc = len(w), i - start[wid], _next_class(skel.words, wid)
        left = w[o - 1] if o else "^"
        tail, end = w[o:o + 4], "$" + nc if o + 4 >= n else ""
        own = [f"0|{w}|{o}"] if o < n - 3 else [f"0|{w}|{o}|{nc}"] + ([f"0|{w}|{o}|C"] if nc != "C" else [])
        ctxs = own + [f"2|{left}|{tail}{end}", f"3|{w[o:o + 3]}{'$' + nc if o + 3 >= n else ''}", f"4|{_shape(left)}|{_shape(tail)}{end}"]
        events, base = [], {}
        for weights, nxt, dev in moves:
            if dev & WRITTEN_EZAFE and nxt - i >= 2:
                mask, he = _canon(dev & ~(WRITTEN_EZAFE | EZAFE_LONG)), "u" if weights == "uu" else "-" if weights == "u-" else "m"
                key = f"u{nxt - i}.{mask}"
            else:
                mask, he = _canon(dev), None
                key = f"{weights}{nxt - i}.{mask}"
            events.append((key, he))
            base[key] = math.exp(-LICENCE * COST[mask])
        p = dict(zip(base, self._smooth(ctxs, base, list(base.values()))))
        g = self._ezafe(w)
        gs = g["u"] + g["-"] + g["m"]
        return [(weights, nxt, dev, p[k] * (g[he] / gs if he else 1.0)) for (weights, nxt, dev), (k, he) in zip(moves, events)]

    def _forward(self, skel, offered):
        """The mass of the readings that end in each pattern."""
        trie, pre, n = self.trie, self.pre, len(skel)
        arrive = [{} for _ in range(n + 1)]
        arrive[0][0] = 1.0
        hits = {}
        for i in range(n):
            a0 = arrive[i]
            if not a0:
                continue
            if _glide(skel, i, DEVICES):
                g, a1 = self._ezafe(skel.words[skel.word[i - 1]]), {}
                z = g["0"] + g["u"] + g["-"]
                for node, a in a0.items():
                    for out, landed in (("0", node), ("u", trie.walk(node, "u")), ("-", trie.walk(node, "-"))):
                        if landed is not None:
                            a1[landed] = a1.get(landed, 0.0) + a * g[out] / z
            else:
                a1 = a0
            if trie.caesura and i and skel.word[i] != skel.word[i - 1]:
                a2 = dict(a1)
                for node, a in a1.items():
                    half = trie.children[node].get(CAESURA)
                    if half is not None:
                        a2[half] = a2.get(half, 0.0) + a
            else:
                a2 = a1
            for weights, nxt, dev, p in offered[i]:
                into = arrive[nxt]
                for realized, licence in _pattern_slots(weights, i, DEVICES):
                    for node, a in a2.items():
                        f = p * self._ebdal(pre[node] + "uu") if licence == EBDAL else p * self.initial if licence else p
                        landed = trie.walk(node, realized)
                        if landed is not None:
                            into[landed] = into.get(landed, 0.0) + a * f
                        if nxt != n:
                            if trie.caesura and not licence and skel.word[nxt] != skel.word[nxt - 1]:
                                for edge in (trie.spill(node, realized), trie.clip(node, realized)):
                                    if edge is not None:
                                        into[edge] = into.get(edge, 0.0) + a * f
                        elif not licence:  # the last syllable of a hemistich counts long whatever it is
                            for child in trie.children[node].values():
                                if trie.terminal[child] is not None and child != landed:
                                    hits[trie.terminal[child]] = hits.get(trie.terminal[child], 0.0) + a * f
        for node, a in arrive[n].items():
            if trie.terminal[node] is not None:
                hits[trie.terminal[node]] = hits.get(trie.terminal[node], 0.0) + a
        return hits

    def _weigh(self, line):
        """The line's mass in each metre, most first, the mass of all its readings, and its letters; None if unreadable."""
        try:
            skel = prepare(line, marks=MARKS)
        except ScriptError:
            return None
        start = [a for a, _ in _word_spans(skel)]
        offered = [self._offered(skel, i, start) for i in range(len(skel))]
        mass = {}
        for index, m in self._forward(skel, offered).items():
            for label in self.inventory.pattern_labels[self.trie.patterns[index]]:
                mass[label] = mass.get(label, 0.0) + m
        reach = [1.0] + [0.0] * len(skel)
        for i, moves in enumerate(offered):
            if reach[i]:
                for _, nxt, _, p in moves:
                    reach[nxt] += reach[i] * p
        return sorted(mass.items(), key=lambda x: -x[1]), reach[-1], len(skel)

    def _answer(self, weighed, t):
        if weighed is None:
            return Answer((), "unreadable", 0.0, 0.0, ())
        mass, every, letters = weighed
        kept = {label: m for label, m in mass[:TOP] if m >= mass[0][1] * CUT}
        if not kept:
            return Answer((), "no metre", 0.0, 0.0, ())
        share = {label: m ** POWER * (1 + self.inventory.poems[label]) ** PRIOR for label, m in kept.items()}
        ranked = sorted(share, key=share.get, reverse=True)[:2]
        total = sum(share.values())
        x = [1.0, max(math.log(kept[ranked[0]] / every), -30.0), letters / 10]
        verse = 1 / (1 + math.exp(-sum(a * b for a, b in zip(VERSE, x))))
        shares = tuple((label, share[label] / total) for label in ranked)
        for given in (shares[:1], shares[:2]):
            confidence = verse * sum(s for _, s in given)
            if confidence >= t:
                return Answer(tuple(label for label, _ in given), None, confidence, verse, shares)
        return Answer((), "no metre" if verse < t else "several metres", 0.0, verse, shares)

    def read(self, line: str, wrong: float = 2) -> Answer:
        """The line's metre, or its first two, or a refusal, at most ``wrong`` answers in 100 wrong (2 or 1)."""
        return self._answer(self._weigh(line), POINTS[wrong])

    def poem(self, text: str, wrong: float = 2) -> Poem:
        """The metre with the largest sum over the poem's lines of the log of its share of a line's readings, each
        floored at a hundred-thousandth; its lead over the second, per line read; and each line's answer."""
        score, lines, read = {}, [], 0
        for line in hemistichs(text):
            weighed = self._weigh(line)
            lines.append((line, self._answer(weighed, POINTS[wrong])))
            if weighed:
                read += 1
                for label, m in weighed[0]:
                    score[label] = score.get(label, 0.0) + max(math.log(m / weighed[1]), FLOOR) - FLOOR
        ranked = sorted(score, key=score.get, reverse=True)
        if not ranked:
            return Poem(None, 0.0, tuple(lines))
        return Poem(ranked[0], (score[ranked[0]] - (score[ranked[1]] if len(ranked) > 1 else 0)) / read, tuple(lines))

    def best(self, line: str, metre: str) -> tuple[float, tuple[Syllable, ...]] | None:
        """The likeliest reading of the line in ``metre``: its probability and its syllables."""
        try:
            skel = prepare(line, marks=MARKS)
        except ScriptError:
            return None
        trie = Trie([p for p in self.trie.patterns if metre in self.inventory.pattern_labels[p]], self.inventory.caesuras)
        pre, n, start = _prefixes(trie), len(skel), [a for a, _ in _word_spans(skel)]
        arrive, done = [{} for _ in range(n + 1)], (0.0, None)
        arrive[0][0] = (1.0, None)

        def offer(store, node, p, trail):
            if p > store.get(node, (0.0,))[0]:
                store[node] = (p, trail)

        for i in range(n):
            here = dict(arrive[i])
            if _glide(skel, i, DEVICES):
                g = self._ezafe(skel.words[skel.word[i - 1]])
                z = g["0"] + g["u"] + g["-"]
                for node, (a, trail) in arrive[i].items():
                    here[node] = (a * g["0"] / z, trail)
                for node, (a, trail) in arrive[i].items():
                    for out in "u-":
                        landed = trie.walk(node, out)
                        if landed is not None:
                            used = GLIDE | (EZAFE_LONG if out == LONG else 0)
                            offer(here, landed, a * g[out] / z, (trail, Syllable("", skel.word[i], out, device_names(used))))
            if trie.caesura and i and skel.word[i] != skel.word[i - 1]:
                for node, (a, trail) in list(here.items()):
                    half = trie.children[node].get(CAESURA)
                    if half is not None:
                        offer(here, half, a, trail)
            for weights, nxt, dev, p in self._offered(skel, i, start):
                letters = "".join(skel.chars[i:nxt])
                for realized, licence in _pattern_slots(weights, i, DEVICES):
                    for node, (a, trail) in here.items():
                        f = p * self._ebdal(pre[node] + "uu") if licence == EBDAL else p * self.initial if licence else p
                        step = (trail, Syllable(letters, skel.word[i], realized, device_names(dev | licence)))
                        landed = trie.walk(node, realized)
                        if landed is not None:
                            offer(arrive[nxt], landed, a * f, step)
                        if nxt != n:
                            if trie.caesura and not licence and skel.word[nxt] != skel.word[nxt - 1]:
                                spilled = trie.spill(node, realized)
                                if spilled is not None:
                                    offer(arrive[nxt], spilled, a * f, step)
                                clipped = trie.clip(node, realized)
                                if clipped is not None:
                                    offer(arrive[nxt], clipped, a * f, (trail, Syllable(letters, skel.word[i], LONG, device_names(dev | OVERLONG))))
                        elif not licence:
                            for ch, child in trie.children[node].items():
                                if trie.terminal[child] is not None and child != landed and a * f > done[0]:
                                    done = (a * f, (trail, Syllable(letters, skel.word[i], ch, device_names(dev | FINAL))))
        for node, (a, trail) in arrive[n].items():
            if trie.terminal[node] is not None and a > done[0]:
                done = (a, trail)
        if not done[0]:
            return None
        out, trail = [], done[1]
        while trail is not None:
            trail, syllable = trail
            out.append(syllable)
        return done[0], tuple(reversed(out))


@lru_cache(maxsize=1)
def reader() -> Reader:
    """The shipped model over the scanner's list of metres, built once (kept in GHAZAL_NLP_CACHE, if set)."""
    return Reader(*table(), scanner().inventory)
