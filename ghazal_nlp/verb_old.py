"""Old and poetic verb forms that ``verb`` leaves unread.

بـ on a past form (بگفت، بیامد), alone or with a negative (بندانی), the مـ of
prohibition (مرو), the continuous ـی (رفتمی، رفتمانی), the perfect in ـست
(شنیدستم), همی (همی‌گوید), می before بـ or ن (می‌برود), ـا on a past form (گفتا),
نا for نیا (نامد), the optative (کناد، مباد، مشنواد), old forms of بودن (ست،
اند), and the verbs and preverb pairs of the old lists (یارستن، اندر آمدن).
Each reading is the analyser's reading of the form the rule rewrites to, with
the rule named. A rule that fires on a word Moin lists as a noun, adjective or
adverb (بهشت، بچشمم) gives nothing, except the closed lists.
A form of today's keeps today's readings first; an old one after them (گفتی, also
"he would say"; بپرسید, also "he asked") names its rule.
``pair`` reads همی، می and نمی written apart from their verb, ``constructions`` the
old tenses of two words or more (گفته آمد، خواهد کردن).
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache
from itertools import product

from .text import fold
from .verb import AUXILIARIES, BOVAD, DATA, MARKS, ZWNJ, Analysis, Analyzer, Construction, Stems, analyzer, fits, load_preverbs
from .verb import constructions as todays

CLITICS = ("شان", "مان", "تان", "ش", "م", "ت")
MI = "می" + ZWNJ
SUFFIXES = (*CLITICS, "ی", "ها", "ان", "هایی", "هاش", "هام", "هات")
PERFECT = {"ستم": "ام", "ستی": "ای", "ست": "است", "ستیم": "ایم", "ستید": "اید", "ستند": "اند"}
# The stems whose optative in ـاد is met in classical verse; جهاد and فرهاد are words.
OPTATIVE = re.compile("(م?)((?:ب?(?:کن|ده|رس|بین|مان|دار|ریز|گردان)|آمرز|بیامرز))اد")
PREFIXED_OPTATIVE = re.compile("([مب])(شنو|نمای|یفزای|پای|گیر|ستان|رسان)ادا?")
# Old forms of بودن, read even where the word list has them.
CLOSED = {"ست": ("short_copula", "است"), "اند": ("short_copula", "اند"), "ند": ("short_copula", "اند"),
          "مباد": ("optative", "نباشد"), "مبادا": ("optative", "نباشد"), "بادا": ("optative", "باشد"),
          "نیستی": ("budan", "نیست")}
# Preverbs that are no prepositions, so one standing apart is still the verb's.
APART = frozenset("اندر فراز فرود فرا فرو وا فا ها".split())
UNMARKED = (("old:short_copula",), ("old:prohibitive_me",))  # سِت، مِنه are other words
COPULA_ENDINGS = ("ند", "یم", "ید", "م", "ی", "اند", "ام", "ای", "ایم", "اید", "است")
# A half-space that joins two words (بن‌رود، بم‌گذار) or the letters of a name leaves no old form.
JOINED = re.compile(f"(?<!می)(?<!ه){ZWNJ}")
# The added ی on a present: بدانندی، خواهندی; after any other stem without a prefix it is a word or a name (هلندی، ترسیمی).
PRESENT_I = re.compile("(?:(کن|دان|خواه|باش|گوی|دار)|[بن].+)(?:ند|یم)ی")
# The person is a pronoun before the added ی: رفتمانی is رفتیم + ی.
PRONOUN_I = {"مانی": "یم", "تانی": "ید", "یتان": "ید", "یتی": "ی", "تی": "ی"}
# The person said twice: رفتیمان. After a verb that takes an object the second is likelier the object (دیدیمان).
DOUBLE_ENDING = {"یمان": "یم", "یتان": "ید", "ندشان": "ند"}
# می before these may be wine (می خورد), so a reading of می apart names that.
WINE = frozenset("خوردن نوشیدن دادن ریختن آوردن خواستن کشیدن گرفتن فروختن خریدن".split())

# These have no passive, so ایستاده آمد is "came standing".
INTRANSITIVE = frozenset("شدن گشتن گردیدن بودن آمدن رفتن گذشتن رسیدن ایستادن افتادن مردن زیستن نشستن خفتن خوابیدن ماندن خاستن افسردن".split())


@lru_cache(maxsize=1)
def _words() -> frozenset[str]:
    with open(DATA / "verb-old-words.tsv", encoding="utf-8") as f:
        return frozenset(w for w in map(str.strip, f) if w and not w.startswith("#"))


@lru_cache(maxsize=1)
def _listed() -> dict[tuple[str, ...], str]:
    """The verbs and the preverb pairs of the old lists, with their flags."""
    rows = [line.split("\t") for name in ("verb-old-stems.tsv", "verb-old-preverbs.tsv")
            for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    out = {}
    for row in rows:
        if row[0].endswith("ن"):  # one key for each stem, so that آورید is old and آورد is not
            out.update({(row[0], stem): row[-1] for cell in row[1:3] for stem in cell.split("|")})
        else:
            out[tuple(row[:2])] = row[-1]
    return out


@lru_cache(maxsize=1)
def _old() -> Analyzer:
    verbs = [*analyzer().stems.verbs, *Stems.load(DATA / "verb-old-stems.tsv").verbs]
    return Analyzer(Stems(verbs), [*load_preverbs(), *load_preverbs(DATA / "verb-old-preverbs.tsv")])


@lru_cache(maxsize=1024)
def _readings(form: str):
    """Its readings, those from an old stem of a verb of today's (آورید for آورد) last."""
    return sorted(_old().analyze(form).readings, key=lambda r: (r.base_lemma or r.lemma, r.stem) in _listed())


def _verbal(form: str, tense: str | None = None):
    return [r for r in _readings(form) if r.verb_form != "participle" and (r.person or r.mood == "imperative")
            and (tense is None or r.tense == tense) and "colloquial" not in r.rules]


def _finite(form: str, tense: str | None = None):
    return [r for r in _verbal(form, tense) if r.person]


def _unprefixed(form: str):
    """The verb after its بـ or ن: بگفت, and with the glide بیامد، بیفتاد."""
    yield form[1:]
    if form[1:3] == "یا":
        yield "آ" + form[3:]
    if form[1:2] == "ی":
        yield "ا" + form[2:]


def _continuous(form: str):
    """A past without its added ی: رفتمی is رفتم + ی."""
    for ending, person in PRONOUN_I.items():
        if form.endswith(ending) and _third(form[:-len(ending)]):
            yield form[:-len(ending)] + person
    if form.endswith("ی") and any(r.aspect in ("perfective", "imperfective") or form.endswith("هاندی") for r in _finite(form[:-1], "past")):
        yield form[:-1]


def _third(form: str) -> bool:
    return any((r.person, r.number) == (3, "sing") for r in _finite(form, "past"))


def _mi(rest: str):
    """می before a form with its own بـ or ن, or with the added ی."""
    starts = [("", MI, rest)]
    if rest[:1] in ("ب", "ن"):
        starts += [("mi_be", MI, x) if rest[0] == "ب" else ("mi_n", "ن" + MI, x) for x in _unprefixed(rest)]
    for rule, mi, form in starts:
        if rule and _finite(mi + form):
            yield rule, mi + form
        yield from (("continuous_i", mi + x) for x in _continuous(form))
        if form.endswith("دی") and _finite(mi + form[:-1], "present"):
            yield "present_i", mi + form[:-1]


def _rules(bare: str, token: str = ""):
    if bare in CLOSED:
        return [CLOSED[bare]]
    out = []
    if m := OPTATIVE.fullmatch(bare):
        out.append(("optative", ("ن" if m[1] else "") + m[2] + "د"))
    elif m := PREFIXED_OPTATIVE.fullmatch(bare):
        out.append(("optative", ("ن" if m[1] == "م" else "ب") + m[2] + "د"))
    out += [("verb", x) for x in dict.fromkeys((token or bare, bare)) if _verbal(x) or _participle(x)]
    if (hami := bare.startswith("همی")) and len(bare) > 5 and _finite(MI + bare[3:]):
        out.append(("hami", MI + bare[3:]))
    if bare.startswith("نا") and len(bare) > 3 and (_finite("نیا" + bare[2:]) or _participle("نیا" + bare[2:])):
        out.append(("na_for_nia", "نیا" + bare[2:]))
    if (m := re.fullmatch(r"(.+?)ه?(ستم|ستی|ست|ستیم|ستید|ستند)", bare)) and _finite(form := m[1] + "ه" + ZWNJ + PERFECT[m[2]]):
        out.append(("st_perfect", form))
    if bare.startswith("ب"):
        out += [("be_past", x) for x in _unprefixed(bare) if _finite(x, "past")]
        for head, tense in (("بنه", None), ("بن", "present")):
            if bare.startswith(head) and any(r.person and r.mood != "imperative" for r in _verbal("ن" + bare[len(head):], tense)):
                out.append(("be_n", "ن" + bare[len(head):]))
    out += [("continuous_i", x) for x in _continuous(bare)]
    for ending, person in DOUBLE_ENDING.items():
        form = bare.removesuffix(ending) + person
        if bare.endswith(ending) and any(r.lemma in INTRANSITIVE or r.lemma == "کردن" for r in _finite(form, "past")):
            out.append(("double_ending", form))
    if (m := PRESENT_I.fullmatch(bare)) and any(m[1] or not bare.startswith(r.stem) for r in _finite(bare[:-1], "present")):
        out.append(("present_i", bare[:-1]))
    if bare.endswith("ا") and _third(bare[:-1]) and analyzer().analyze(bare[:-1]).readings:
        out.append(("past_a", bare[:-1]))
    if bare.startswith("م") and (not bare.startswith("می") or bare.startswith("میا") and len(bare) > 4) \
            and any(r.mood == "imperative" for r in analyzer().analyze("ن" + bare[1:]).readings):
        out.append(("prohibitive_me", "ن" + bare[1:]))
    return out


def _participle(form: str) -> bool:
    return any(r.verb_form == "participle" for r in _readings(form))


def _word(bare: str) -> bool:
    words, by_past = _words(), analyzer().stems.by_past
    stem = re.sub("(یمی?|ید|ندی?)$", "", bare)
    if not {bare, stem} & words and (by_past.get(stem) and stem != bare or any(by_past.get(stem.removeprefix(p)) for p in ("ب", *_old().preverbs) if stem.startswith(p))):  # برفت is not برف + ت
        return False
    old = {x[k:] for x in (bare, re.sub("(یم|ید|ند|م|ی)$", "", bare)) for k in range(1 + bare.startswith("ب"))}
    if bare not in words and any(len(k) == 2 and k[1] in old and k[0].endswith("ن") and "word" not in f for k, f in _listed().items()):  # خستند، یارستم، بیارست
        return False
    cuts = [bare] + [bare[:-len(s)] for s in SUFFIXES if bare.endswith(s) and len(bare) > len(s) + 1]
    cuts += [c[:-1] for c in list(cuts) if c.endswith("ی") and len(c) > 2]
    # a preposition written joined (بگوش، بچشمم، زدادش), unless a bare past stem follows (بگذشت)
    return any(c in words for c in cuts) or any(c[1:] in words and not by_past.get(c[1:]) for c in cuts if c[:1] in "بزک" and len(c) > 3)


def _read(token: str, fired):
    """The readings of the forms the rules rewrite ``token`` to."""
    for rule, form in fired:
        continuous = rule.endswith("continuous_i")
        for r in _readings(form):
            if "colloquial" in r.rules or not (r.person or r.mood == "imperative" or r.verb_form == "participle"):
                continue
            if (rule == "present_i" and r.tense != "present" or r.tense != "past" and (continuous or rule.endswith("past_a") or rule == "be_past")
                    or rule == "optative" and r.mood != "subjunctive" or rule == "be_n" and (r.mood == "imperative" or r.polarity == "pos")
                    or rule == "double_ending" and (r.tense, r.number) != ("past", "plur")
                    or rule == "prohibitive_me" and _key(r) in _listed() or rule == "verb" and not _old_verb(token, r)):
                continue
            name = f"old:{rule}"
            if rule == "verb":
                name = "verb:living" if "living" in _listed()[_key(r)] else "old:verb"
            yield replace(r, token=token, aspect="imperfective" if continuous and r.aspect == "perfective" else r.aspect,
                          rules=(*r.rules, name))


def _key(r) -> tuple[str, ...]:
    return (r.preverb, r.base_lemma) if r.preverb else (r.lemma, r.stem)


def _old_verb(token: str, r) -> bool:
    """A listed verb or pair, unless the form is likelier a word: a noun with the copula (بلندند، خسته‌اند), or a noun
    from the present stem of a pair (بازنگری، فروکش)."""
    flags = _listed().get(_key(r))
    if flags is None or "zwnj_missing" in r.rules or r.tense == "present" and "past" in flags:
        return False
    bare, words = token.replace(ZWNJ, ""), _words()
    with_copula = any(bare.endswith(e) and bare[:-len(e)] in words for e in COPULA_ENDINGS)
    if r.preverb:
        noun = r.tense == "present" and (r.person, r.number) == (2, "sing") and not (r.mood == "imperative" and r.preverb in ("فراز", "فرود"))
        return not noun and not (with_copula and (r.aspect == "perfect" or r.preverb == "فا"))  # برجسته‌اند، فارسند
    past = r.tense == "past" and (bare.endswith(r.stem) or bare.startswith(r.stem) and r.aspect != "perfect" and "word" not in flags)  # قاپید is not قاپ + ید
    return not (not past and with_copula
                or r.tense == "present" and r.stem in words and "می" + ZWNJ not in token and (r.person, r.number) != (3, "sing"))


def _beside(bare: str, found: Analysis):
    """The old reading of a form that today reads otherwise: گفتی، بپرسید، نیستی."""
    if bare in CLOSED:
        return [CLOSED[bare]]
    past = [r for r in found.readings if r.tense == "past" and "colloquial" not in r.rules]
    if any((r.person, r.number) == (2, "sing") and r.aspect in ("perfective", "imperfective") for r in past):
        return [("continuous_i", found.token[:-1])]
    if past:
        return []
    return [*([("be_past", x) for x in _unprefixed(bare) if _finite(x, "past")] if bare.startswith("ب") else []), ("verb", bare)]


def analyze(token: str) -> Analysis:
    """The analyser's readings of ``token``, then those of an old form."""
    token = fold(token.strip())
    if (plain := MARKS.sub("", token)) != token and not BOVAD.fullmatch(token):
        found = analyze(plain)
        readings = tuple(r for r in found.readings if fits(token, r) and not (token[1] in "\u064f\u0650" and r.rules[-1:] in UNMARKED))
        return replace(found, readings=readings)
    found = analyzer().analyze(token)
    bare = token.replace(ZWNJ, "")
    if found.readings:
        old = (r for r in _read(token, _beside(bare, found)) if "old:be_past" not in r.rules or not r.preverb)
        return replace(found, readings=tuple(dict.fromkeys((*found.readings, *old))))
    if bare != token and analyzer().analyze(bare).readings:
        return found
    if JOINED.search(token) and token.partition(ZWNJ)[0] not in _old().preverbs:
        return found
    fired = _rules(bare, token)
    if token.startswith(("همی" + ZWNJ, MI)):
        fired += _mi(token.partition(ZWNJ)[2])
    if bare.startswith("ب") and len(bare) > 4:   # بگفتا، بدیدمی، بیامدی
        fired += [("be_" + rule, form) for x in _unprefixed(bare) for rule, form in _rules(x)
                  if rule == "continuous_i" or not fired and rule in ("past_a", "st_perfect")]
    if fired and bare not in CLOSED and fired[0][0] not in ("optative", "double_ending") and _word(bare):
        return Analysis(token, (), "old_form_or_word")
    readings = tuple(dict.fromkeys(_read(token, fired)))
    return Analysis(token, readings) if readings else found


def pair(left: str, right: str) -> Analysis | None:
    """همی، می or نمی written apart from the verb after it, read as one form; a preverb may stand before it (برهمی گشت)."""
    a, b = (MARKS.sub("", fold(x.strip())) for x in (left, right))
    m = re.fullmatch("(.*?)(همی|می|نمی)", a)
    if not m or m[1] and m[1] not in _old().preverbs:
        return None
    mi, hami = m[1] + ("" if m[2] != "نمی" else "ن") + MI, m[2] == "همی"
    rule = "hami_apart" if hami else "mi_apart"
    today = analyzer().analyze(mi + b).readings
    found = sorted(((r, () if r in today or not today else ("old:verb",)) for r in _finite(mi + b)), key=lambda x: bool(x[1]))
    if not found and not m[1]:
        found = [(r, (f"old:{name}",)) for name, form in (_mi(b) if m[2] != "نمی" else [("continuous_i", mi + x) for x in _continuous(b)])
                 for r in _finite(form)]
    if not found and hami and not m[1]:
        found = [(replace(r, aspect="imperfective"), ()) for r in _finite(b)]
    if not found:
        return None
    if any(r.tense == "past" and (r.person, r.number) == (2, "sing") for r, _ in found):
        found += [(r, ("old:continuous_i",)) for r in _finite(mi + b[:-1], "past")]
    wine = a == "می" and any(r.lemma in WINE for r, _ in found)
    return Analysis(f"{left} {right}", tuple(replace(r, token=f"{left} {right}", rules=(*r.rules, f"old:{rule}", *more, *(("wine_possible",) if wine else ())))
                                             for r, more in found))


def _others(token: str, first: bool):
    """(rule, analysis) of the word as it stands, and of today's word where an old tense has another."""
    word = analyze(token)
    bare = word.token
    if first:
        yield (), word
        if not word.readings and bare.startswith("ب") and bare.endswith("ه"):  # بگرفته alone may be به گرفته
            yield (), Analysis(bare, tuple(_read(bare, [("be_past", x) for x in _unprefixed(bare) if _participle(x)])))
        if m := re.fullmatch("ب(ن?)(خواه.+)", bare):
            yield ("old:be_future",), analyzer().analyze(m[1] + m[2])
        return
    yield (), word
    if came := tuple(replace(r, lemma="شدن") for r in word.readings if r.lemma == "آمدن"):  # an auxiliary of the passive, as شدن is today
        yield ("old:passive_amadan",), replace(word, readings=came)
    if bare.endswith("ن") and _third(bare[:-1]):
        yield ("old:full_infinitive",), _old().analyze(bare[:-1])
    for form in _continuous(bare):
        if form in AUXILIARIES:
            yield ("old:continuous_i",), analyzer().analyze(form)


def _todays_clause(after: Analysis, future: Construction) -> bool:
    """بخواهد before a noun (بخواهد شکست دهد) or its own verb (بخواهید برگردید) is "want"."""
    return after.token in _words() or any((r.tense, r.person, r.number) == ("present", future.person, future.number) for r in after.readings)


def constructions(*tokens: str, separator: str = " ") -> tuple[Construction, ...]:
    """The tenses of ``verb.constructions`` and the old ones: بـ on the participle or on خواستن, the passive with آمدن,
    the future with the full infinitive, the added ی on the auxiliary. ``rules`` names what is old."""
    out = {}
    if len(tokens) > 2 and tokens[0] in APART:  # فراز رسیده است، فرو نخواهد ایستاد
        k = 2 if re.fullmatch("[بن]*خواه.+", tokens[1]) else 1
        joined = (*tokens[1:k], tokens[0] + ZWNJ + tokens[k], *tokens[k + 1:])
        out = {c: replace(c, tokens=tuple(tokens)) for c in constructions(*joined, separator=separator) if any(r.preverb == tokens[0] for r in c.components)}
    for words in product(*(_others(t, not i) for i, t in enumerate(tokens))):
        rules = [r for more, _ in words for r in more]
        for c in todays(*(w for _, w in words), separator=separator):
            if ("old:full_infinitive" in rules and c.construction != "future"
                    or "old:passive_amadan" in rules and (c.voice != "passive" or c.lemma in INTRANSITIVE)
                    or rules == ["old:be_future"] and _todays_clause(words[1][1], c)):
                continue
            parts = tuple(replace(r, lemma="آمدن") if r.lemma == "شدن" and r.stem[0] == "آ" else r for r in c.components)
            named = [*rules, *(x for r in parts for x in r.rules if x.startswith("old:"))]
            c = replace(c, tokens=tuple(tokens), components=parts, rules=tuple(dict.fromkeys(named)))
            out.setdefault(replace(c, rules=(), components=()), c)
    return tuple(sorted(out.values(), key=lambda c: bool(c.rules)))
