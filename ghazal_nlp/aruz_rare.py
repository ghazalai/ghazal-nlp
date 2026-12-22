"""Metres beyond the scanner's list.

``metres()`` lists 586 weight strings, each with its standing and where it is known from. ``reader().read`` says when a
text may be in one of them. ``aruz_model``'s own answers don't change: a rare metre is named beside them for a couplet
or a poem, and only listed as possible for a single hemistich. The probabilities are ``aruz_model``'s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from . import aruz_model
from .aruz import ScriptError, Trie, _word_spans, hemistichs, prepare

DATA = Path(__file__).parent / "data"
KEEP = 1e-9  # the least share of a line's readings kept
GAMMA, LEAD, LINE, LISTED = 0.75, -1.0, 1.5, 2  # what a hemistich lists
LEAST, CLEAR = 9, 5  # a couplet's metre: its fewest syllables, and how many times likelier than any other rare one
SEEN, AMONG, MISSED = 1e-5, 3, 1e-4  # its least share and lowest place in a hemistich; a common metre's share where it has none
THETA, PHI, BETA, FIT, SURE, MOST = 1.0, 0.7, 0.5, 0.03, 13, 40  # a poem


@dataclass(frozen=True, slots=True)
class Metre:
    pattern: str
    cut: int | None  # the syllables before the break, where the line has two halves
    standing: str  # A: whole poems known; B: a line or a list; C: no poem known
    source: str
    metre: str  # the metre the pattern is filed under: itself, or the one it is a variant of
    weight: float


@dataclass(frozen=True, slots=True)
class Rare:
    metre: str | None
    sure: bool
    possible: tuple[tuple[str, ...], ...]  # for each of one or two hemistichs
    common: tuple[str | None, ...]  # the common metre nearest a hemistich that aruz_model refused and that lists a rare one


@lru_cache(maxsize=1)
def metres() -> dict[str, Metre]:
    out = {}
    with open(DATA / "aruz-rare.tsv", encoding="utf-8") as f:
        next(row for row in f if not row.startswith("#"))
        for row in f:
            pattern, cut, standing, source, metre, _, weight = row.rstrip("\n").split("\t")
            out[pattern] = Metre(pattern, int(cut) if cut else None, standing, source, metre, float(weight))
    return out


class Reader:
    def __init__(self, released: aruz_model.Reader, rows: dict[str, Metre]):
        self.released, self.poems = released, released.inventory.poems
        self.label = {p: labels[0] for p, labels in released.inventory.pattern_labels.items()}
        own = {p for p, r in rows.items() if r.metre == p}
        self.metre = {p: r.metre for p, r in rows.items() if r.metre in own}
        self.twin = {p: r.metre for p, r in rows.items() if r.metre in released.inventory.label_patterns}
        self.weight = {m: max(r.weight for r in rows.values() if r.metre == m) for m in own}
        self.trie = Trie(sorted({*self.label, *rows}), {**released.inventory.caesuras, **{p: r.cut for p, r in rows.items() if r.cut}})
        self.wide = aruz_model.Reader(tuple(released.index), released.counts, SimpleNamespace(caesura_trie=self.trie))

    def _line(self, text):
        """The share of the line's readings in each common metre, in each rare one, and in each common metre through a
        string that differs from it only in the first syllable; None if it can't be read."""
        try:
            skel = prepare(text, marks=aruz_model.MARKS)
        except ScriptError:
            return None
        start = [a for a, _ in _word_spans(skel)]
        offered = [self.wide._offered(skel, i, start) for i in range(len(skel))]
        reach = [1.0] + [0.0] * len(skel)
        for i, moves in enumerate(offered):
            if reach[i]:
                for _, nxt, _, p in moves:
                    reach[nxt] += reach[i] * p
        held, rare, twin = {}, {}, {}
        if reach[-1]:
            for k, m in self.wide._forward(skel, offered).items():
                p, s = self.trie.patterns[k], m / reach[-1]
                into, metre = (held, self.label[p]) if p in self.label else (twin, self.twin[p]) if p in self.twin else (rare, self.metre.get(p))
                if s >= KEEP and metre:
                    into[metre] = into.get(metre, 0.0) + s
        return held, rare, twin

    def _listed(self, found):
        """The rare metres a line lists, at most two, and the common metre that weighs most."""
        held, rare, twin = found
        weigh = lambda share, poems: math.log10(share) + GAMMA * math.log10(1 + poems)
        shares = {m: held.get(m, 0.0) + twin.get(m, 0.0) for m in held | twin}
        common = max(shares, key=lambda m: weigh(shares[m], self.poems[m]), default=None)
        bar = weigh(shares[common], self.poems[common]) + LEAD if common else -math.inf
        ranked = sorted(((s, m) for m, s in rare.items()), reverse=True)[:LISTED]
        return tuple(m for s, m in ranked if s >= 10**-LINE and weigh(s, self.weight[m]) >= bar), common

    def _couplet(self, a, b):
        """The rare metre that weighs most over a couplet, or None: a metre weighs the product of its shares of the
        two hemistichs times its poems and one."""
        shares = [{m: held.get(m, 0.0) + twin.get(m, 0.0) for m in held | twin} for held, _, twin in (a, b)]
        common = max((math.prod(max(s.get(m, 0.0), MISSED) for s in shares) * (1 + self.poems[m]) for m in shares[0] | shares[1]), default=0.0)
        joint = {m: s * b[1][m] * (1 + self.weight[m]) for m, s in a[1].items() if m in b[1]}
        best = max(joint, key=joint.get, default=None)
        if best and len(best) >= LEAST and all(rare[best] >= SEEN and best in sorted(rare, key=rare.get, reverse=True)[:AMONG] for _, rare, _ in (a, b)):
            if joint.pop(best) >= max(common, CLEAR * max(joint.values(), default=0.0)):
                return best
        return None

    def _poem(self, lines):
        read, score, rare = 0, {}, {}
        above = lambda s: max(math.log(s), aruz_model.FLOOR) - aruz_model.FLOOR
        for found in map(self._line, lines[:MOST]):
            if found is None:
                continue
            read += 1
            held, mine, _ = found
            for metre, s in held.items():
                score[metre] = score.get(metre, 0.0) + above(s)
            top = max(held.values(), default=0.0)
            for metre, s in mine.items():
                total, fits = rare.get(metre, (0.0, 0))
                rare[metre] = total + above(s), fits + (s >= FIT * max(top, s))
        won = None
        for metre, (total, fits) in rare.items():
            total += BETA * math.log(self.weight[metre])
            if score and total >= max(score.values()) + THETA * read and fits >= PHI * read and (won is None or total > won[0]):
                won = total, metre
        return Rare(won[1], read >= SURE, (), ()) if won else Rare(None, False, (), ())

    def read(self, text: str) -> Rare:
        """The rare metre of a couplet or a poem, or None; whether it is sure (a poem of under 13 hemistichs isn't);
        and, for one or two hemistichs not given a metre, the rare metres each may be in."""
        lines = hemistichs(text)
        if len(lines) > 2:
            return self._poem(lines)
        found = [self._line(x) or ({}, {}, {}) for x in lines]
        if len(lines) == 2 and (metre := self._couplet(*found)):
            return Rare(metre, True, (), ())
        answers = [self.released.read(x).metres for x in lines]
        listed = [self._listed(f) for f in found]
        return Rare(None, False, tuple(rare for rare, _ in listed), tuple(common if rare and not a else None for (rare, common), a in zip(listed, answers)))


@lru_cache(maxsize=1)
def reader() -> Reader:
    """The shipped rare metres beside ``aruz_model.reader()``, built once."""
    return Reader(aruz_model.reader(), metres())
