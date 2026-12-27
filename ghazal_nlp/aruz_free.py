"""Free (Nimaic) verse: a poem keeps one metre, and each line takes as much of it as it wants.

A line may stop at any foot of the poem's metre or at a cut foot, down to a single one, and its last syllable counts long
whatever it is. ``reader().read`` finds the bahr that takes the poem's lines at the least cost, each line's cut of it, and
the lines that leave it. ``metres`` is ``aruz.scan_poem``'s answer, where whole lines do about as well or the standard line has
its length. A line alone fits cuts of many metres, so it gets no answer, only the cuts and the share of each bahr.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

from .aruz import (
    COMMON, FEET, LONG, MAX_LINES, SHORT, Inventory, MetreEntry, Scanner, ScriptError, device_names, hemistichs, poem_of, prepare, scanner,
)

# The feet that open a line, and after the stroke the ones it goes on repeating.
BAHRS = {
    "رمل": ("| فاعلاتن",),
    "رمل مخبون": ("فاعلاتن | فعلاتن", "| فعلاتن"),
    "هزج": ("| مفاعیلن",),
    "هزج اخرب": ("مفعول | مفاعیل", "مفعول مفاعلن | مفاعیل"),
    "هزج مکفوف": ("| مفاعیل",),
    "رجز": ("| مستفعلن",),
    "رجز مطوی": ("| مفتعلن",),
    "رجز مخبون": ("| مفاعلن", "| مفتعلن مفاعلن"),
    "مضارع": ("مفعول | فاعلات مفاعیل", "مفعول فاعلات مفاعیل فعل |"),
    "مجتث": ("| مفاعلن فعلاتن",),
    "خفیف": ("| فعلاتن مفاعلن", "فاعلاتن مفاعلن | فعلاتن مفاعلن"),
    "متقارب": ("| فعولن",),
    "متدارک": ("| فاعلن",),
    "متدارک مخبون": ("| فعلن",),
    "کامل": ("| متفاعلن",),
    "منسرح": ("| مفتعلن فاعلن", "| مفتعلن فاعلات", "| مفاعلن فاعلن"),
    "سریع": ("مفتعلن مفتعلن فاعلن |",),
}
NAMES = {weights: foot for foot, weights in reversed(FEET.items())}
LONGEST = 12  # feet
SHORT_END = 0.75  # the ranking cost of stopping on a short place of the metre
AGAINST = 3  # and of a line read against the lexicon
CAP = 6  # the most a line may say against a bahr; past it the line leaves the metre
SHARPNESS = 1.2  # turns costs into shares
HABIT = 0.5  # what the poem's usual lengths and beginnings weigh where a line fits two
NEAR = 0.3  # cuts this close are as good
VERSE = 2.0  # the most ten syllables of verse cost
WHOLE = 1.35  # the most a line may lose, on average, where a poem is read in whole lines


@dataclass(frozen=True, slots=True)
class Cut:
    bahr: str
    feet: str
    pattern: str
    weights: str
    licences: int
    devices: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    cuts: tuple[Cut, ...] = ()  # the line's own, then any as good; none where it leaves the metre or can't be read


@dataclass(frozen=True, slots=True)
class Poem:
    metres: tuple[str, ...] = ()
    bahr: str | None = None
    standard: str | None = None
    confidence: float = 0.0
    bahrs: tuple[tuple[str, float], ...] = ()
    lines: tuple[Line, ...] = ()
    reason: str | None = None


def _bahr_cuts(strings):
    """{pattern: (its feet, whether it stops on a short place)} of a bahr."""
    out = {}
    for s in strings:
        head, tail = (part.split() for part in s.split("|"))
        feet, before, names = head + (tail * LONGEST)[:LONGEST - len(head)] if tail else head, "", []
        for foot in feet:
            w = FEET[foot]
            for k in range(1, len(w) + 1):
                last = w[:k - 1] + LONG
                out.setdefault(before + last, (" ".join([*names, NAMES[last]]), w[k - 1] == SHORT))
            before, names = before + w, [*names, foot]
    return out


class Reader:
    def __init__(self, whole: Scanner):
        self.whole = whole
        self.cuts = {bahr: _bahr_cuts(strings) for bahr, strings in BAHRS.items()}
        patterns = sorted({p for cuts in self.cuts.values() for p in cuts})
        self.bahrs = {p: tuple(b for b, cuts in self.cuts.items() if p in cuts) for p in patterns}
        entries = [MetreEntry("فعلن" if p.endswith("uu-") else "cut", p, "cut", 0) for p in patterns]
        self.scan = replace(whole, inventory=Inventory(entries), devices=replace(whole.devices, initial_long=False))
        poems = {p: sum(whole.inventory.poems[m] for m in labels) for p, labels in whole.inventory.pattern_labels.items()}
        self.common, self.usual = {}, {}
        for b, cuts in self.cuts.items():
            held = {p: poems[p] for p in cuts if p in poems}
            self.common[b] = math.log10(1 + sum(n / len(self.bahrs[p]) for p, n in held.items()))
            usual = {p for p, n in held.items() if n >= min(COMMON, max(held.values()))}
            self.usual[b] = usual | {LONG + p[1:] for p in usual if p.startswith("uu--")}

    def _fits(self, text, against=False):
        """{bahr: {pattern: (cost, reading)}} for a line."""
        fits = {b: {} for b in BAHRS}
        try:
            skel = prepare(text, marks=self.scan.marks)
        except ScriptError:
            return fits
        for gate, extra in ((self.scan._gate(skel), 0), (None, AGAINST))[:1 + against]:
            for index, hit in self.scan._search(skel, gate, True).items():
                pattern = self.scan.trie.patterns[index]
                for b in self.bahrs[pattern]:
                    cost = hit[4] + extra + SHORT_END * self.cuts[b][pattern][1]
                    if cost < fits[b].get(pattern, (math.inf,))[0]:
                        fits[b][pattern] = cost, hit
        return fits

    def _shares(self, lines):
        """Each bahr's share, the likeliest first, from what the lines cost in it and how common it is."""
        costs = {b: -common for b, common in self.common.items()}
        for fits in lines:
            least = {b: min(_least(fits[b]), 99) for b in BAHRS}
            for b in BAHRS:
                costs[b] += min(least[b] - min(least.values()), CAP)
        weights = {b: math.exp(SHARPNESS * (min(costs.values()) - cost)) for b, cost in costs.items()}
        return sorted(((b, w / sum(weights.values())) for b, w in weights.items()), key=lambda x: -x[1])

    def _cut(self, bahr, pattern, hit):
        return Cut(bahr, self.cuts[bahr][pattern][0], pattern, hit[1], hit[0], device_names(hit[2]))

    def read(self, text: str) -> Poem:
        """A poem, one line to a row."""
        rows = hemistichs(text, 1)
        lines = [self._fits(row) for row in rows]
        if not any(any(fits.values()) for fits in lines):
            return Poem(lines=tuple(map(Line, rows)), reason="unreadable")
        shares = self._shares(lines)
        if len(rows) > 1:
            lines = [self._fits(row, True) if _least(fits[shares[0][0]]) > AGAINST else fits for row, fits in zip(rows, lines)]
            shares = self._shares(lines)
        bahrs = tuple((b, round(s, 3)) for b, s in shares if s >= 0.01)
        if len(rows) == 1:
            best = [(b, *min(lines[0][b].items(), key=lambda x: x[1][0])) for b, _ in bahrs if lines[0][b]]
            return Poem(bahrs=bahrs, lines=(Line(rows[0], tuple(self._cut(b, p, hit) for b, p, (_, hit) in best)),), reason="one line")
        bahr, (metres, whole) = shares[0][0], self._whole(rows, lines, shares[0][0])
        patterns = self.whole.inventory.label_patterns[metres[0]] if metres else ()
        if whole:
            held = {b for p in patterns for b in self.bahrs.get(p, ())}
            bahr = next((b for b, _ in shares if b in held), None)
            if not bahr:
                return Poem(metres, lines=tuple(map(Line, rows)))
        fitted, sizes = [fits[bahr] for fits in lines], {len(p) for p in patterns if bahr in self.bahrs.get(p, ())}
        read = self._settle(fitted)
        cost, syllables = sum(min(_least(fits), CAP) for fits in fitted), sum(len(cuts[0]) for cuts in read if cuts)
        firsts = [cuts[0] for cuts, fits in zip(read, fitted) if _least(fits) <= CAP]
        if not whole and cost * 10 > VERSE * syllables and len(self._standard(firsts, self.whole.inventory.pattern_labels) or "") not in sizes:
            return Poem(bahrs=bahrs, lines=tuple(map(Line, rows)), reason="no metre")
        read = [cuts if _least(fits) <= CAP else [] for cuts, fits in zip(self._settle(fitted, True), fitted)]
        standard = self._standard([cuts[0] for cuts in read if cuts], self.usual[bahr])
        if not whole and len(standard or "") not in sizes:
            metres = ()
        return Poem(metres, bahr, standard and self.cuts[bahr][standard][0], round(dict(shares)[bahr], 3), bahrs,
                    tuple(Line(row, tuple(self._cut(bahr, p, fits[p][1]) for p in cuts)) for row, fits, cuts in zip(rows, fitted, read)))

    def _whole(self, rows, lines, bahr):
        """``scan_poem``'s metres, and whether reading the poem in whole lines costs little more than in cuts of the bahr."""
        scans = [self.whole.scan(row) for row in rows]
        full = [s for s, row in zip(scans, rows) if hemistichs(row)]
        metres = poem_of(full[:MAX_LINES], len(full), self.whole.inventory.poems).metres
        lost = sum(min(dict(s.costs).get(metres[0], CAP), CAP) - min(_least(fits[bahr]), CAP) for s, fits in zip(scans, lines)) if metres else math.inf
        return metres, lost <= WHOLE * len(rows)

    def _settle(self, lines, alike=False):
        """Each line's cuts, the cheapest first, once the lengths the poem uses are weighed in; with ``alike``, also how many
        of the lines that long begin the same. The first syllable is each line's own: فاعلاتن or فعلاتن."""
        weighed = lines = [{p: cost for p, (cost, _) in fits.items()} for fits in lines]
        for _ in range(2):
            firsts = [min(cuts, key=cuts.get) for cuts in weighed if cuts]
            usual, begun = Counter(map(len, firsts)), Counter(p[1:n] for p in firsts for n in range(1, len(p)))
            long = Counter(n for p in firsts for n in range(len(p) + 1))
            weighed = [{p: c - HABIT * math.log((usual[len(p)] + 0.5) * ((begun[p[1:-1]] + 1) / (long[len(p)] + 1) if alike else 1))
                        for p, c in cuts.items()} for cuts in lines]
        return [[p for p in sorted(cuts, key=cuts.get) if cuts[p] <= min(cuts.values()) + NEAR] for cuts in weighed]

    def _standard(self, patterns, usual):
        """The commonest cut of the length most lines have; a length that is a usual metre goes first."""
        sizes, whole = Counter(map(len, patterns)), {len(p) for p in patterns if p in usual}
        size = max(sizes, key=lambda n: (n in whole, sizes[n], n), default=0)
        return Counter(p for p in patterns if len(p) == size).most_common(1)[0][0] if size else None


def _least(cuts):
    return min((cost for cost, _ in cuts.values()), default=math.inf)


@lru_cache(maxsize=1)
def reader() -> Reader:
    """The shipped scanner over the cuts of every bahr, built once."""
    return Reader(scanner())
