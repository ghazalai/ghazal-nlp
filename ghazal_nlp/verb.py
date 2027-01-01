"""Persian verbs: analysis and generation from a stem inventory.

Every valid reading of a token is returned, each naming the rules that built
it. An unknown stem abstains. Light-verb constructions are syntax and are not
analysed; tenses of two words or more (رفته بودم، دیده شده است) are read by
``constructions`` over the analysed tokens, and a whole verb group (باید رفته
باشد، می‌خواهد ببیندش) by ``groups``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .text import fold

ZWNJ = "‌"
DATA = Path(__file__).parent / "data"
MI, NEG_MI, SUBJ, NEG = "می", "نمی", "ب", "ن"

PRESENT_ENDINGS = {"م": (1, "sing"), "ی": (2, "sing"), "د": (3, "sing"), "یم": (1, "plur"), "ید": (2, "plur"), "ند": (3, "plur")}
PAST_ENDINGS = {"م": (1, "sing"), "ی": (2, "sing"), "": (3, "sing"), "یم": (1, "plur"), "ید": (2, "plur"), "ند": (3, "plur")}
COPULA = {"ام": (1, "sing"), "ای": (2, "sing"), "است": (3, "sing"), "ایم": (1, "plur"), "اید": (2, "plur"), "اند": (3, "plur")}
SPOKEN_PRESENT = {**PRESENT_ENDINGS, "ه": (3, "sing"), "ین": (2, "plur"), "ن": (3, "plur")}
SPOKEN_PAST = {**PAST_ENDINGS, "ین": (2, "plur"), "ن": (3, "plur")}
SPOKEN_PERFECT = {**COPULA, **{e: v for e, v in SPOKEN_PAST.items() if e not in ("", "ند")}}  # رفته‌م، رفته‌ین
# The copula and its negative; هست + ending is the present of بودن.
COPULAS = {"است": (3, "sing", "pos"), "هست": (3, "sing", "pos"), "نیست": (3, "sing", "neg"),
           **{"نیست" + e: (*v, "neg") for e, v in PRESENT_ENDINGS.items() if e != "د"}}
SPOKEN_COPULAS = {stem + e: (*v, polarity) for stem, polarity in (("هس", "pos"), ("نیس", "neg"), ("نیست", "neg"))
                  for e, v in SPOKEN_PAST.items() if e != "ند" and stem + e not in COPULAS}

# A bare present stem is an imperative or a noun, never a finite verb, except
# the impersonal می‌توان, بتوان, نتوان, which has no personal subject.
IMPERSONAL = frozenset({"توان"})
# The verbs a bare spoken present in ه، ن or ین is read for (کار کنه، دارن، باشین); after any other stem it is
# likely another word (نامه، درون، پایین).
LIGHT = frozenset("کردن شدن داشتن بودن دادن زدن گرفتن خوردن آمدن".split())
# After these ـش stands for the subject (رفتش، هستش); آمدش, نبودش and مردش are likelier nouns.
SUBJECT_SH = frozenset("رفت نرفت اومد نیومد شد نشد افتاد نیفتاد بود هست نیست".split())
# Forms of a verb that are other words, or بگویند as it is said.
HOMOGRAPHS = {**dict.fromkeys("گندم گندی بگندم بگند نگند".split(), "گندیدن"), "ترکانی": "ترکاندن", "غلتانی": "غلتاندن", "چرانی": "چراندن"}
# The prefix inside spoken ایستادن: وایمیسه، واینسا.
STAND = re.compile(rf"وا(?:ی{ZWNJ}?)?(ن?می{ZWNJ}?|ن)(?=ست?)")
STAND_IMPERATIVES = {"وایسا": "وایس", "وایستا": "وایست"}
# Vowel marks go before a word is looked up, but not one on the last letter (مردِ، قالَ): no verb ends in one.
MARKS = re.compile("[\u064e-\u0652](?!$)")
# بُوَد, whose fatha tells it from بود.
BOVAD = re.compile("(نَ?)?بُ?وَ(م|ی|د|یم|ید|ند)")
UD_ASPECT = {"imperfective": "Imp", "perfective": "Perf", "perfect": "Perf", "imperfective_perfect": "Imp"}


@dataclass(frozen=True, slots=True)
class Verb:
    infinitive: str
    past: tuple[str, ...]
    present: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Reading:
    token: str
    lemma: str
    stem: str
    stem_type: str
    tense: str
    aspect: str | None
    mood: str
    person: int | None
    number: str | None
    polarity: str
    verb_form: str | None = None
    preverb: str | None = None
    base_lemma: str | None = None
    rules: tuple[str, ...] = ()

    def features(self) -> str:
        """UD-shaped features, comparable with treebank FEATS."""
        parts = [f"Tense={'Past' if self.tense == 'past' else 'Pres'}"]
        if self.aspect:
            parts.append(f"Aspect={UD_ASPECT[self.aspect]}")
        parts.append(f"Mood={self.mood.title()}")
        if self.person:
            parts.append(f"Person={self.person}")
        if self.number:
            parts.append(f"Number={'Sing' if self.number == 'sing' else 'Plur'}")
        parts.append(f"Polarity={'Neg' if self.polarity == 'neg' else 'Pos'}")
        if self.verb_form:
            parts.append(f"VerbForm={'Part' if self.verb_form == 'participle' else 'Fin'}")
        if self.aspect == "imperfective_perfect":
            parts.append("Construction=ImperfectivePerfect")
        return "|".join(parts)


@dataclass(frozen=True, slots=True)
class Analysis:
    token: str
    readings: tuple[Reading, ...]
    abstention: str | None = None


class Stems:
    def __init__(self, verbs=()):
        self.verbs = list(verbs)
        self.by_past: dict[str, list[Verb]] = {}
        self.by_present: dict[str, list[Verb]] = {}
        self.by_infinitive = {}
        for verb in self.verbs:
            for stem in verb.past:
                self.by_past.setdefault(stem, []).append(verb)
            for stem in verb.present:
                self.by_present.setdefault(stem, []).append(verb)
            self.by_infinitive.setdefault(verb.infinitive, verb)

    def __len__(self) -> int:
        return len(self.verbs)

    @classmethod
    def load(cls, path: Path = DATA / "verb-stems.tsv") -> Stems:
        rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
        split = lambda cell: tuple(x for x in cell.strip().split("|") if x != "-")
        return cls(Verb(i.strip(), split(p), split(s)) for i, p, s, *_ in rows)


def load_preverbs(path: Path = DATA / "verb-preverbs.tsv") -> list[tuple[str, str]]:
    """Attested (preverb, base infinitive) pairs."""
    return [tuple(line.split("\t")[:2]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def _split_ending(body: str, endings):
    for ending in sorted(endings, key=len, reverse=True):
        if ending == "":
            yield body, ""
        elif body.endswith(ending) and len(body) > len(ending):
            yield body[:-len(ending)], ending


def _epenthetic(table: dict, stem: str):
    """After ب or ن an initial آ is written یا and an initial ا is written ی
    (بیاورد، بیفتد، نینداخت), so یاور may be آور and یفت may be افت."""
    yield from ((stem, v) for v in table.get(stem, ()))
    if stem.startswith("یا"):
        yield from (("آ" + stem[2:], v) for v in table.get("آ" + stem[2:], ()))
    if stem.startswith("ی"):
        yield from (("ا" + stem[1:], v) for v in table.get("ا" + stem[1:], ()))


def _after_prefix(stem: str) -> str:
    """بیاور، بیفت; a stem already in ای keeps its ا (بایست)."""
    if stem.startswith("ای"):
        return stem
    return "یا" + stem[1:] if stem.startswith("آ") else "ی" + stem[1:] if stem.startswith("ا") else stem


def _with_preverb(preverb: str, form: str) -> str:
    return preverb + (ZWNJ if preverb[-1] in "شس" else "") + form


def _stem_allowed(stem: str, alternates, *, prefixed: bool) -> bool:
    """A listed alternate that drops an initial ا (افت → فت) or turns آ into یا
    (آور → یاور) stands only after ب, ن or می."""
    return prefixed or not any(
        (base.startswith("ا") and stem == base[1:]) or (base.startswith("آ") and stem == "یا" + base[1:])
        for base in alternates
    )


@lru_cache(maxsize=256)
def _said(word: str) -> list:
    """The letters and marks of the ways ``word`` is said, from the vowel lexicon; one said less than once in twenty is left out."""
    from . import vowels  # a large table, needed only when a token has marks

    ways = vowels.lookup(word)
    return [vowels.slots(vowels.full(w.form)) for w in ways if w.count * 20 >= sum(x.count for x in ways)]


def fits(marked: str, r: Reading) -> bool:
    """Whether the vowel marks of a token allow a reading: کُرد is not from کردن, nor مَردم from مردن."""
    from . import vowels

    letters = vowels.slots(marked)
    plain = "".join(x for x, _ in letters)

    def ways(part: str, word: str) -> list:
        return [w[i:i + len(part)] for w in _said(word) if (i := "".join(x for x, _ in w).find(part)) >= 0]

    def agrees(part: str, said: list) -> bool:
        here = [set(m) - {"\u0651", "\u0652"} for _, m in letters[plain.find(part):][:max(len(part) - 1, 1)]]
        return not said or any(all(mine <= set(m) for mine, (_, m) in zip(here, w)) for w in said)

    stem = r.stem if r.stem in plain else r.stem[1:]  # بیاور from آور
    said = ways(stem, r.base_lemma or r.lemma if r.tense == "past" else MI + ZWNJ + r.stem + "د")
    # بـ is said بُ only before a stem in ـُ (بُکن); بُرهان is no verb.
    be = letters[0] == ["ب", "\u064f"] and r.tense == "present" and r.mood != "indicative" and plain.startswith(SUBJ + stem)
    return ("colloquial" not in r.rules and all(x == "ر" or "\u0651" not in m for x, m in letters)  # پرّید, but not دوّم
            and agrees(stem, said) and (not r.preverb or agrees(r.preverb, ways(r.preverb, r.preverb)))
            and not (be and said and not any("\u064f" in w[0][1] for w in said)))


class Analyzer:
    def __init__(self, stems: Stems | None = None, preverbs=None, spoken: Stems | None = None):
        self.stems = stems if stems is not None else Stems.load()
        spoken = spoken if spoken is not None else Stems.load(DATA / "verb-colloquial.tsv")
        self.spoken = Stems([*self.stems.verbs, *(Verb(v.infinitive, *(tuple(s.lstrip("+") for s in x) for x in (v.past, v.present)))
                                                  for v in spoken.verbs)])
        self.colloquial = {(v.infinitive, s.lstrip("+")) for v in spoken.verbs for s in (*v.past, *v.present)}
        self.prefix_only = {s[1:] for v in spoken.verbs for s in (*v.past, *v.present) if s.startswith("+")}
        self.preverbs: dict[str, set[str]] = {}
        for preverb, base in load_preverbs() if preverbs is None else preverbs:
            if base in self.stems.by_infinitive:
                self.preverbs.setdefault(preverb, set()).add(base)

    def analyze(self, token: str) -> Analysis:
        """Every reading of ``token``. A form written without its ZWNJ (میرود،
        رفتهاند) is read as written with it."""
        token = fold(token.strip())
        if not token:
            return Analysis(token, (), "empty")
        if m := BOVAD.fullmatch(token):
            token = MARKS.sub("", token)
            return Analysis(token, tuple(Reading(token, "بودن", "باش", "present", "present", None, mood, *PRESENT_ENDINGS[m[2]],
                                                 "neg" if m[1] else "pos", rules=("bovad",)) for mood in ("indicative", "subjunctive")))
        if (plain := MARKS.sub("", token)) != token:
            found = self.analyze(plain)
            readings = tuple(r for r in found.readings if fits(token, r))
            return replace(found, readings=readings, abstention=None if readings else "unknown_stem")
        for copulas, rules in ((COPULAS, ("copula",)), (SPOKEN_COPULAS, ("copula", "colloquial"))):
            if token in copulas:
                return Analysis(token, (Reading(token, "بودن", "هست", "present", "present", None, "indicative", *copulas[token], rules=rules),))
        if token == "باد":  # زنده باد
            return Analysis(token, (Reading(token, "بودن", "باش", "present", "present", None, "subjunctive", 3, "sing", "pos",
                                            rules=("optative",)),))
        found = self._analyze(token)
        if found.readings:
            return self._with_homographs(token, found.readings)
        if "ئی" in token:  # the older spelling: بگوئی، گوئیم; formal only, or پائین is پای + ین
            newer = token.replace("ئی", "یی")
            readings = [replace(r, token=token, rules=(*r.rules, *(("zwnj_missing",) if form != newer else ()), "hamza_spelling"))
                        for form in (newer, *self._unjoined(newer)) for r in self._analyze(form).readings]
            if readings:
                return Analysis(token, tuple(dict.fromkeys(readings)))
        for spoken in (False, True):
            readings = [replace(r, token=token, rules=(*r.rules, *(("zwnj_missing",) if form != token else ()),
                                                        *(("colloquial",) if spoken else ())))
                        for form in (*self._unjoined(token), *((token,) if spoken else ()))
                        for r in self._analyze(form, spoken).readings]
            if readings:
                return self._with_homographs(token, readings)
        if token.endswith("ش"):
            readings = tuple(replace(r, token=token, rules=tuple(dict.fromkeys((*r.rules, "colloquial", "subject_sh"))))
                             for r in self.analyze(token[:-1]).readings if r.lemma in INTRANSITIVE and (r.person, r.number) == (3, "sing")
                             and ((r.tense, r.aspect) == ("past", "imperfective") or token[:-1] in SUBJECT_SH))
            return Analysis(token, readings, None if readings else found.abstention)
        return found

    def _with_homographs(self, token: str, readings) -> Analysis:
        """With the readings a form has from the colloquial stem of another verb: بریم is ببریم and برویم.
        The spoken verb comes first (بریم، بدم، پاشم), but after a formal past (ندید، برید، می‌دید)."""
        lemmas = {r.lemma for r in readings}
        past = any(r.tense == "past" and r.lemma != "ریدن" for r in readings)
        more = () if token.endswith("ند") else [
            replace(r, token=token, rules=(*r.rules, *(("zwnj_missing",) if form != token else ()), "colloquial"))
            for form in (token, *self._unjoined(token)) for r in self._analyze(form, True).readings
            if r.lemma not in lemmas and r.tense == "present" and (r.base_lemma or r.lemma) in ("رفتن", "دادن", "شدن")
            and len(r.stem) == 1 and (r.preverb == "پا" or not r.preverb and "bare_subjunctive" not in r.rules)]
        return Analysis(token, tuple(dict.fromkeys((*readings, *more) if past else (*more, *readings))))

    @staticmethod
    def _unjoined(token: str):
        for prefix in (NEG_MI, MI):
            if token.startswith(prefix) and token[len(prefix):][:1] != ZWNJ and len(token) > len(prefix) + 1:
                yield prefix + ZWNJ + token[len(prefix):]
                break
        if ZWNJ in token:
            return
        for copula in sorted(COPULA, key=len, reverse=True):
            head = token[:-len(copula)]
            if token.endswith(copula) and copula != "است" and head.endswith("ه") and len(head) > 2:
                yield head + ZWNJ + copula

    def _analyze(self, token: str, spoken: bool = False) -> Analysis:
        if spoken and (stand := STAND.match(token)):
            token = stand[1] + (ZWNJ if stand[1].endswith("می") else "") + "وای" + token[stand.end():]
        readings = [r for polarity, aspect, mood, body in self._prefixes(token)
                    for r in self._body(token, body, polarity, aspect, mood, prefixed=body != token, spoken=spoken)
                    if r.lemma != HOMOGRAPHS.get(token)]
        readings += self._compounds(token, spoken)
        if readings:
            readings = list(dict.fromkeys(readings))
            readings.sort(key=lambda r: (r.lemma, r.tense, r.mood, r.person or 0))
            return Analysis(token, tuple(readings))
        return Analysis(token, (), "unknown_stem")

    def _compounds(self, token: str, spoken: bool = False):
        """An attested preverb before the inflected base (برنمی‌دارد) or after
        می (می‌بردارد), with at most one ZWNJ at its edge."""
        for preverb, bases in self.preverbs.items():
            paths = []
            if token.startswith(preverb):
                rest = token[len(preverb):].removeprefix(ZWNJ)
                paths += [(*p, p[3] != form, "preverb_before_inflection") for form in (rest, *(self._unjoined(rest) if spoken else ()))
                          for p in self._prefixes(form)]
            for polarity, aspect, mood, body in self._prefixes(token):
                if not spoken and aspect == "imperfective" and body.startswith(preverb):
                    paths.append((polarity, aspect, mood, body[len(preverb):].removeprefix(ZWNJ), True, "mi_before_preverb"))
            for polarity, aspect, mood, body, prefixed, rule in paths:
                if spoken and prefixed and aspect is None and body.startswith("ا"):  # دربیار، not دربار
                    continue
                bare = aspect is None and mood == "indicative" and polarity == "pos"
                parsed = list(self._body(token, body, polarity, aspect, mood, prefixed=prefixed, bare_imperative=bare, spoken=spoken))
                if bare:  # a compound subjunctive may omit ب
                    parsed += [replace(r, mood="subjunctive") for r in tuple(parsed)
                               if r.stem_type == "present" and r.mood == "indicative"]
                for r in parsed:
                    if r.lemma in bases and not (spoken and token.replace(ZWNJ, "") == preverb + r.lemma):
                        yield replace(r, lemma=_with_preverb(preverb, r.lemma), preverb=preverb, base_lemma=r.lemma,
                                      rules=(*r.rules, f"separable_preverb:{rule}"))

    def _prefixes(self, token: str):
        """(polarity, aspect, mood, body) for every prefix reading."""
        if token.startswith(NEG_MI + ZWNJ):
            yield "neg", "imperfective", "indicative", token[len(NEG_MI) + 1:]
            return
        if token.startswith(MI + ZWNJ):
            yield "pos", "imperfective", "indicative", token[len(MI) + 1:]
            return
        yield "pos", None, "indicative", token
        if token.startswith(SUBJ) and len(token) > 2:
            yield "pos", None, "subjunctive", token[1:]
        if token.startswith(NEG) and len(token) > 2:
            yield "neg", None, "indicative", token[1:]
            yield "neg", None, "subjunctive", token[1:]

    def _body(self, token, body, polarity, aspect, mood, *, prefixed=False, bare_imperative=False, spoken=False):
        if body == "بایستی" or body == "بایست" and aspect:  # variants of باید, not past or second person
            body = "باید"
        if spoken and polarity == "neg" and aspect is None and body.startswith("اورد"):  # they say نیاورد; ناورد is battle
            return
        if spoken and body.startswith("وایس"):
            bare_imperative = body != "وایس"
        stems = self.spoken if spoken else self.stems
        past, present = stems.by_past, stems.by_present
        present_endings, past_endings = (SPOKEN_PRESENT, SPOKEN_PAST) if spoken else (PRESENT_ENDINGS, PAST_ENDINGS)
        plain = (lambda table, stem: ((stem, v) for v in table.get(stem, ()) if prefixed or stem not in self.prefix_only)) \
            if spoken else (lambda table, stem: ((stem, v) for v in table.get(stem, ())))
        lookup = _epenthetic if prefixed and aspect is None and not spoken else plain
        if ZWNJ in body:  # the perfect: رفته‌ام
            head, _, tail = body.rpartition(ZWNJ)
            persons = SPOKEN_PERFECT if spoken else COPULA
            if tail in persons and head.endswith(("ته", "ده")) and (tail != "ی" or aspect):  # رفته‌ی alone is likelier the ezafe
                for stem, verb in lookup(past, head[:-1]):
                    yield Reading(token, verb.infinitive, stem, "past", "past",
                                  "imperfective_perfect" if aspect == "imperfective" else "perfect",
                                  mood, *persons[tail], polarity, "finite" if aspect == "imperfective" else None,
                                  rules=("perfect",))
            return
        if body.endswith(("ته", "ده")) and (aspect == "imperfective" or (aspect is None and mood == "indicative")):
            for stem, verb in lookup(past, body[:-1]):
                yield Reading(token, verb.infinitive, stem, "past", "past",
                              "imperfective_perfect" if aspect else "perfect", mood, None, None, polarity,
                              "participle", rules=("mi_participle" if aspect else "past_participle",))
        if mood != "subjunctive":  # ب does not attach to a past stem
            for written, ending in _split_ending(body, past_endings):
                for stem, verb in lookup(past, written):
                    if stem == "رف" and ending:  # the ت comes back before a vowel
                        continue
                    yield Reading(token, verb.infinitive, stem, "past", "past", aspect or "perfective",
                                  "indicative", *past_endings[ending], polarity)
        for written, ending in _split_ending(body, present_endings):
            for stem, verb in lookup(present, written):
                if spoken and stem in ("ا", "ار") and aspect is None:  # بیام and بیارن after ب, not بام or بارن
                    continue
                if (verb.infinitive, stem) in self.colloquial and ending == ("ند" if stem[-1] == "ا" else "د" if len(stem) == 1 else None):
                    continue  # می‌خواند and می‌شد are other forms: they say میخوان and میشه
                full = stem in ("خواه", "هست") and ending in ("ن", "ین")  # خواهن دید and هستن are indicative
                if spoken and ending in ("ه", "ن", "ین") and not prefixed and not bare_imperative and verb.infinitive not in LIGHT and not full:
                    continue
                # A stem with a glide alternate takes it before ی: می‌گوید is گوی+د, not گو+ید.
                if not _stem_allowed(stem, verb.present, prefixed=prefixed) or (
                        ending.startswith("ی") and stem + "ی" in verb.present):
                    continue
                if not (spoken and aspect is None and mood == "indicative" and verb.infinitive != "داشتن" and not full):  # spoken: کنه is only a subjunctive
                    yield Reading(token, verb.infinitive, stem, "present", "present", aspect, mood,
                                  *present_endings[ending], polarity)
                if aspect is None and mood == "indicative" and polarity == "pos" and not prefixed:
                    # A bare present is also the subjunctive without ب: باشد، کار کند.
                    yield Reading(token, verb.infinitive, stem, "present", "present", None, "subjunctive",
                                  *present_endings[ending], polarity, rules=("bare_subjunctive",))
                if ending in ("ید", "ین") and aspect is None and (mood == "subjunctive" or bare_imperative):
                    yield Reading(token, verb.infinitive, stem, "present", "present", None, "imperative",
                                  2, "plur", polarity, rules=("imperative",))
        if body in IMPERSONAL and prefixed:
            for verb in present.get(body, ()):
                yield Reading(token, verb.infinitive, body, "present", "present", aspect, mood, 3, "sing", polarity)
        if (mood == "subjunctive" or bare_imperative) and body not in IMPERSONAL:
            for stem, verb in lookup(present, STAND_IMPERATIVES.get(body, body)):
                if _stem_allowed(stem, verb.present, prefixed=prefixed) and not (spoken and len(stem) == 1):
                    yield Reading(token, verb.infinitive, stem, "present", "present", None, "imperative",
                                  2, "sing", polarity)

    def conjugate(self, infinitive: str, *, tense="present", mood="indicative", person=3, number="sing",
                  polarity="pos", aspect=None) -> str | None:
        """A finite form, or None when the paradigm has no such cell."""
        verb = self.stems.by_infinitive.get(infinitive)
        if verb is None:
            for preverb, bases in self.preverbs.items():
                base = infinitive.removeprefix(preverb).removeprefix(ZWNJ)
                if base == infinitive or base not in bases:
                    continue
                form = self.conjugate(base, tense=tense, mood=mood, person=person, number=number,
                                      polarity=polarity, aspect=aspect)
                if form is None:
                    return None
                if tense == "present" and mood in ("subjunctive", "imperative") and polarity == "pos":
                    form = form.removeprefix(SUBJ)
                    stem = self.stems.by_infinitive[base].present[0]
                    if stem.startswith("آ"):
                        form = "آ" + form[2:]
                    elif stem.startswith("ا") and not stem.startswith("ای"):
                        form = "ا" + form[1:]
                return _with_preverb(preverb, form)
            return None
        cell = (person, number)
        if (cell not in COPULA.values() or (tense == "past" and mood != "indicative")
                or (mood == "imperative" and person != 2) or (tense == "present" and aspect not in (None, "imperfective"))
                or (aspect == "imperfective" and mood != "indicative")):
            return None
        mi = NEG_MI if polarity == "neg" else MI
        if tense == "past":
            copula = next(e for e, v in COPULA.items() if v == cell)
            if aspect == "imperfective_perfect":
                return mi + ZWNJ + verb.past[0] + "ه" + ZWNJ + copula
            if aspect == "perfect":
                return (NEG + _after_prefix(verb.past[0]) if polarity == "neg" else verb.past[0]) + "ه" + (" " if copula == "است" else ZWNJ) + copula
            body = verb.past[0] + next(e for e, v in PAST_ENDINGS.items() if v == cell)
            if aspect == "imperfective":
                return mi + ZWNJ + body
            return NEG + _after_prefix(body) if polarity == "neg" else body
        if not verb.present:
            return None
        ending = next(e for e, v in PRESENT_ENDINGS.items() if v == cell)
        if mood == "imperative":
            ending = "" if number == "sing" else "ید"
        stem = verb.present[0]
        if ending and stem + "ی" in verb.present:
            stem += "ی"
        if mood == "indicative":
            return mi + ZWNJ + stem + ending
        return (NEG if polarity == "neg" else SUBJ) + _after_prefix(stem) + ending


@lru_cache(maxsize=1)
def analyzer() -> Analyzer:
    return Analyzer()


@dataclass(frozen=True, slots=True)
class Construction:
    """A possible tense of two words or more; adjectival participles and lexical شدن,
    داشتن or خواستن can look the same, and negation scope is not resolved."""

    tokens: tuple[str, ...]
    lemma: str
    construction: str
    tense: str
    aspect: str | None
    mood: str
    person: int | None
    number: str | None
    polarity: str
    voice: str
    component_polarities: tuple[str, ...]
    components: tuple[Reading, ...]
    rules: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()  # what each token is: verb, perfect, passive, future, progressive, modal, object, preverb


def _auxiliaries():
    forms = {form: ("perfect", "indicative", p, n, "pos") for form, (p, n) in COPULA.items()}
    for ending, (p, n) in SPOKEN_PAST.items():
        forms["نیست" + ending] = ("perfect", "indicative", p, n, "neg")
        for prefix, polarity in (("", "pos"), ("ن", "neg")):
            forms[prefix + "بود" + ending] = ("past_perfect", "indicative", p, n, polarity)
    for prefix, polarity in (("", "pos"), ("ن", "neg")):
        forms[prefix + "بوده"] = ("remote_past_perfect", "indicative", 3, "sing", polarity)
        forms[prefix + "بوده" + ZWNJ + "ی"] = ("remote_past_perfect", "indicative", 2, "sing", polarity)
        forms[prefix + "باش"] = ("perfect_imperative", "imperative", 2, "sing", polarity)
        for ending, (p, n) in SPOKEN_PRESENT.items():
            forms[prefix + "باش" + ending] = ("perfect_subjunctive", "subjunctive", p, n, polarity)
    return forms


AUXILIARIES = _auxiliaries()
# Before بودن these make an infinitive (بسته بودن), not "they had".
ADJECTIVES = frozenset("""آغشته بایسته آلوده کوفته پیراسته برساخته گسسته شایسته فشرده فرسوده آسوده پیچیده آشفته بازنشسته افسرده بسته پسندیده گسترده نهفته خمیده
    آراسته برافراشته آفریده زاده مرده پوشیده بریده برآمده شکسته شناخته آزموده وابسته آمیخته چسبیده گذشته پیوسته برگزیده آویخته ریخته پراکنده""".split())
# داشم می‌رفتم; alone these are داش, "brother".
SPOKEN_PROGRESSIVE = {form: (Reading(form, "داشتن", "داش", "past", "past", "perfective", "indicative", *v, "pos", rules=("colloquial",)),)
                      for form, v in (*(("داش" + e, v) for e, v in SPOKEN_PAST.items() if e != "ند"), ("داشتش", (3, "sing")))}

# داشتن before a verb of the same person, by its own tense and aspect: the aspect of that verb.
PROGRESSIVE = {("present", None): "imperfective", ("past", "perfective"): "imperfective", ("past", "perfect"): "imperfective_perfect"}


def _impersonal(token: str, aux: Reading) -> bool:
    """باید، نشاید، می‌توان، می‌شود before a short infinitive; شاید there is "perhaps"."""
    if aux.preverb or (aux.person, aux.number) != (3, "sing"):
        return False
    return (aux.mood == "indicative" and (aux.lemma == "بایستن" or aux.lemma == "شایستن" and aux.polarity == "neg") or aux.lemma == "توانستن" and token.endswith("توان")
            or aux.lemma == "شدن" and (aux.aspect == "imperfective" or aux.mood == "subjunctive" and "bare_subjunctive" not in aux.rules))


def _named(parts, name):
    return tuple(name if part == "verb" else part for part in parts)


def constructions(*words: Analysis, separator: str = " ") -> tuple[Construction, ...]:
    """Perfects, past perfects, passives, futures, progressives and impersonals
    over adjacent tokens separated by whitespace only: two, or up to four where
    the auxiliary is itself in such a tense (دیده شده بوده است), which then names
    the passive's construction. The token readings are not changed."""
    if len(words) < 2 or not separator or not separator.isspace():
        return ()
    left, *rest = words
    right = rest[0] if len(rest) == 1 else Analysis("", ())
    tail = right.readings or constructions(*rest, separator=separator)
    out = []

    def add(head, aux, kind, tense, aspect, mood, person, number, aux_polarity, voice="active", head_first=True):
        polarities = (head.polarity, aux_polarity) if head_first else (aux_polarity, head.polarity)
        parts = [getattr(x, "components", (x,)) for x in (head, aux) if x]
        name = "passive" if voice == "passive" else "perfect" if head_first else "modal" if kind == "impersonal" else kind
        named = [getattr(head, "parts", ("verb",)), _named(getattr(aux, "parts", ("verb",)), name)]
        out.append(Construction(tuple(w.token for w in words), head.lemma, kind, tense, aspect, mood, person, number,
                                "neg" if "neg" in polarities else "pos", voice, polarities,
                                sum(parts if head_first else parts[::-1], ()), parts=sum(named if head_first else named[::-1], ())))

    plain = [x for x in tail if x.person and getattr(x, "voice", "active") == "active" and getattr(x, "construction", "") != "progressive"]
    simple = [x for x in plain if getattr(x, "construction", "perfect") == "perfect"]
    for head in left.readings:
        if head.verb_form != "participle":
            continue
        if (aux := AUXILIARIES.get(right.token)) and not (right.token in ("بودن", "نبودن") and left.token in ADJECTIVES):
            kind, mood, person, number, polarity = aux
            add(head, None, kind, "past", head.aspect, mood, person, number, polarity)
            if right.token in ("باشید", "نباشید", "باشین", "نباشین"):
                add(head, None, "perfect_imperative", "past", head.aspect, "imperative", 2, "plur", polarity)
        for aux in plain:
            if head.aspect == "perfect" and (aux.lemma in ("شدن", "گردیدن") or aux.lemma == "گشتن" and aux.tense != "present"):
                add(head, aux, getattr(aux, "construction", "passive"), aux.tense, aux.aspect, aux.mood, aux.person, aux.number,
                    aux.polarity, "passive")
        for aux in simple:
            if aux.lemma == "بودن" and aux.aspect == "perfect":
                add(head, aux, "remote_past_perfect", "past", head.aspect, "indicative", aux.person, aux.number, aux.polarity)
    for aux in left.readings or SPOKEN_PROGRESSIVE.get(left.token, ()):
        if aux.lemma == "داشتن" and aux.mood == "indicative" and aux.polarity == "pos":
            for head in simple:
                if (head.tense == aux.tense and head.aspect == PROGRESSIVE.get((aux.tense, aux.aspect), "") and head.mood == "indicative"
                        and head.polarity == "pos" and aux.person in (None, head.person) and aux.number in (None, head.number)):
                    add(head, aux, "progressive", head.tense, head.aspect, "indicative", head.person, head.number, "pos", head_first=False)
        future = (aux.lemma == "خواستن" and aux.stem == "خواه" and aux.tense == "present"
                  and aux.mood == "indicative" and aux.aspect is None and aux.person is not None)
        if not future and not _impersonal(left.token, aux):
            continue
        for head in right.readings:
            # The short infinitive is the bare past stem, so only that surface is a future.
            if (head.tense == "past" and head.aspect == "perfective" and head.polarity == "pos" and head.person == 3
                    and head.number == "sing" and right.token.replace(ZWNJ, "") == (head.preverb or "") + head.stem):
                if future:
                    add(head, aux, "future", "future", None, "indicative", aux.person, aux.number, aux.polarity, head_first=False)
                else:
                    add(head, aux, "impersonal", aux.tense, aux.aspect, aux.mood, None, None, aux.polarity, head_first=False)
    return tuple(dict.fromkeys(out))


# These take no object (رفتش، شدت) and have no passive: ایستاده آمد is "came standing".
INTRANSITIVE = frozenset("شدن گشتن گردیدن بودن آمدن رفتن گذشتن رسیدن ایستادن افتادن مردن زیستن نشستن خفتن خوابیدن ماندن خاستن افسردن فتادن روییدن".split())
# Nouns and particles that would else be a verb after a modal or before a pronoun: باید بررسی شود، می‌تواند نمونه باشد، نزدش.
NOUNS = frozenset("""بیان بدن بدون بدین نگه نمونه برون دهن آیه آیین نرم نگین نشین نگون نسترن گند هسته دهه نبرد نجوم برهم بدرود نزد خرید راند چید
    بار نیاز بستر نشیب بخار نمک برنج برخورد برنده رستم نشون سرزن واکن سرکش درگیر واگذار نیازی بدهی کشتی بخاری نمکی بستری وارسی نفتی نرمی درمانی سرکشی دریافتی پرداختی شناختی
    بررسی درگیری بازیابی بازنمایی بازخوانی بازشناسی بازگویی بازداری فراگیری فراخوانی واگذاری وادار برانداز فراگیر برآورد باخت بدر بدرد بنه ننه ندار
    بارز بدان بچش بتن برانگیز برنجی درنده""".split())
# Short infinitives that after باید are nearly always the noun: باید شکست را بپذیریم، باید درخواست داد.
NOUN_INFINITIVES = frozenset("درخواست شکست درآمد برخورد برآورد وانمود سود هشت".split())
OBJECT = re.compile(f"(.+?)(?:{ZWNJ}ا?)?(ش|ت|م|شان|تان|مان)")
OBJECT_PERSON = {"م": 1, "مان": 1, "ت": 2, "تان": 2}


def _takes_object(verb: Construction, pronoun: str) -> bool:
    """می‌بینمش, ببینش and دیدمش, but not رفتش, ساختش, دیدنش or چشمم (چشیدن)."""
    from .verb_old import _words

    r = verb.components[-1]
    if verb.voice == "passive" or {verb.lemma, r.base_lemma} & INTRANSITIVE or verb.person == OBJECT_PERSON.get(pronoun, 0):
        return False
    if len(verb.tokens) > 1 or r.aspect == "imperfective" or r.lemma == "داشتن" and r.tense == "present":
        return True
    if r.tense == "past":
        return "zwnj_missing" not in r.rules and ("colloquial" not in r.rules or r.person != 3) and (
            r.token != (r.preverb or "") + r.stem or not r.preverb and r.token not in _words())
    return r.mood != "indicative" and "bare_subjunctive" not in r.rules


def _with_object(token: str):
    """The verb and the pronoun of دیدمش; none in a word of its own (ساختمان) or an old past (بدیدم)."""
    from .verb_old import _words

    m = OBJECT.fullmatch(token)
    if m and m[1] not in NOUNS and token.replace(ZWNJ, "") not in _words() and not (token[0] == "ب" and analyzer().analyze(token[1:]).readings):
        return analyzer().analyze(m[1]), m[2]


def _governs(modal: Construction, verb: Construction) -> bool:
    """باید before a subjunctive or می‌رفت, شاید before a subjunctive, خواستن and توانستن before one of their own person."""
    r = verb.components[0]
    if (modal.construction == "modal" or modal.voice == "passive" or modal.parts[-1] == "object"
            or "bare_subjunctive" in modal.components[0].rules or r.token in NOUNS):
        return False
    if "bare_subjunctive" in r.rules and r.lemma not in LIGHT - {"داشتن"} or "optative" in r.rules:  # باید باشد, not باید روند
        return False
    if modal.lemma in ("بایستن", "شایستن"):
        return modal.mood == "indicative" and (verb.mood == "subjunctive" or modal.lemma == "بایستن" and (
            verb.aspect == "imperfective" and verb.tense == "past" or verb.construction == "past_perfect"))
    return (modal.lemma in ("خواستن", "توانستن") and modal.mood != "imperative" and verb.mood == "subjunctive"
            and (modal.person, modal.number) == (verb.person, verb.number))


def groups(*words: Analysis, separator: str = " ") -> tuple[Construction, ...]:
    """The readings of adjacent words as one whole verb group: a verb, a tense of ``constructions``, or either after
    باید، شاید, خواستن or توانستن (نباید گفته شود، می‌خواهد برود). An object pronoun written on the last word is a
    token of its own (دیدم + ش)."""
    if len(words) > 1 and not separator.isspace():
        return ()
    *before, last = words
    made = constructions(*words, separator=separator)
    if made and not (made[0].construction == "impersonal" and last.token in NOUN_INFINITIVES):
        return made
    if not last.readings and (split := _with_object(last.token)):
        return tuple(replace(c, tokens=(*c.tokens, split[1]), parts=(*c.parts, "object"))
                     for c in groups(*before, split[0], separator=separator) if _takes_object(c, split[1]))
    if not before:
        return tuple(Construction((last.token,), r.lemma, "simple", r.tense, r.aspect, r.mood, r.person, r.number, r.polarity,
                                  "active", (r.polarity,), (r,), parts=("verb",)) for r in last.readings if r.person)
    return tuple(dict.fromkeys(
        Construction(modal.tokens + verb.tokens, verb.lemma, "modal", first.tense, first.aspect, first.mood, verb.person, verb.number,
                     "neg" if "neg" in (modal.polarity, verb.polarity) else "pos", verb.voice, (modal.polarity, verb.polarity),
                     modal.components + verb.components, parts=_named(modal.parts, "modal") + verb.parts)
        for k in range(1, len(words)) for modal in groups(*words[:k], separator=separator) for verb in groups(*words[k:], separator=separator)
        if _governs(modal, verb) for first in [verb if modal.lemma in ("بایستن", "شایستن") else modal]))
