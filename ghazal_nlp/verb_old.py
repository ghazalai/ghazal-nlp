"""Old and poetic verb forms that ``verb`` leaves unread.

بـ on a past form (بگفت), the مـ of prohibition (مرو), the continuous ـی
(رفتمی), the perfect in ـست (شنیدستم), همی (همی‌گوید), ـا on a past form
(گفتا), نا for نیا (نامد), the optative (کناد، مباد), and the copula's short forms (ست، اند).
Each reading is the analyser's reading of the form the rule rewrites to, with
the rule named. A rule that fires on a word Moin lists as a noun, adjective or
adverb (بهشت، بچشمم) gives nothing, except the optative and the copula's short forms.
``pair`` reads همی، می and نمی written apart from their verb.
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache

from .text import fold
from .verb import DATA, ZWNJ, Analysis, analyzer

COPULA = {"ست": "است", "اند": "اند", "ند": "اند"}
CLITICS = ("شان", "مان", "تان", "ش", "م", "ت")
SUFFIXES = (*CLITICS, "ی", "ها", "ان", "هایی", "هاش", "هام", "هات")
PERFECT = {"ستم": "ام", "ستی": "ای", "ست": "است", "ستیم": "ایم", "ستید": "اید", "ستند": "اند"}
# The stems whose optative in ـاد is met in classical verse; جهاد and فرهاد are words.
OPTATIVE = re.compile("(م?)((?:ب?(?:کن|ده|رس|بین|مان|دار|ریز|گردان)|آمرز|بیامرز))اد")
# می before these may be wine (می خورد), so a reading of می apart names that.
WINE = frozenset("خوردن نوشیدن دادن ریختن آوردن خواستن کشیدن گرفتن فروختن خریدن".split())


@lru_cache(maxsize=1)
def _words() -> frozenset[str]:
    with open(DATA / "verb-old-words.tsv", encoding="utf-8") as f:
        return frozenset(w for w in map(str.strip, f) if w and not w.startswith("#"))


def _verbal(form: str, tense: str | None = None):
    return [r for r in analyzer().analyze(form).readings if r.verb_form != "participle" and (r.person or r.mood == "imperative")
            and (tense is None or r.tense == tense) and "colloquial" not in r.rules]


def _finite(form: str, tense: str | None = None):
    return [r for r in _verbal(form, tense) if r.person]


def _rules(bare: str):
    if bare in COPULA:
        return [("short_copula", COPULA[bare])]
    if bare in ("مباد", "مبادا", "بادا"):
        return [("optative", "نباشد" if bare[0] == "م" else "باشد")]
    out = []
    if m := OPTATIVE.fullmatch(bare):
        out.append(("optative", ("ن" if m[1] else "") + m[2] + "د"))
    if bare.startswith("همی") and len(bare) > 5 and _finite("می" + ZWNJ + bare[3:]):
        out.append(("hami", "می" + ZWNJ + bare[3:]))
    if bare.startswith("مین") and _finite("نمی" + ZWNJ + bare[3:]):
        out.append(("mi_n", "نمی" + ZWNJ + bare[3:]))
    if bare.startswith("نا") and len(bare) > 3 and _finite("نیا" + bare[2:]):
        out.append(("na_for_nia", "نیا" + bare[2:]))
    m = re.fullmatch(r"(.+?)(ه?)(ستم|ستی|ست|ستیم|ستید|ستند)", bare)
    if m and analyzer().stems.by_past.get(m[1]):
        out.append(("st_perfect", m[1] + "ه" + ZWNJ + PERFECT[m[3]]))
    if bare.startswith("ب") and _finite(bare[1:], "past"):
        out.append(("be_past", bare[1:]))
    if bare.endswith("ی") and any((r.person, r.number) not in ((2, "sing"), (3, "sing")) for r in _finite(bare[:-1], "past")):
        out.append(("continuous_i", bare[:-1]))
    if bare.endswith("ا") and any(r.person == 3 and r.number == "sing" for r in _finite(bare[:-1], "past")):
        out.append(("past_a", bare[:-1]))
    if bare.startswith("م") and not bare.startswith("می") and any(r.mood == "imperative" for r in analyzer().analyze("ن" + bare[1:]).readings):
        out.append(("prohibitive_me", "ن" + bare[1:]))
    return out


def _word(bare: str) -> bool:
    words, by_past = _words(), analyzer().stems.by_past
    cuts = [bare] + [bare[:-len(s)] for s in SUFFIXES if bare.endswith(s) and len(bare) > len(s) + 1]
    cuts += [c[:-1] for c in list(cuts) if c.endswith("ی") and len(c) > 2]
    # a preposition written joined (بگوش، بچشمم، زدادش), unless a bare past stem follows (بگذشت)
    return any(c in words for c in cuts) or any(c[1:] in words and not by_past.get(c[1:]) for c in cuts if c[:1] in "بزک" and len(c) > 3)


def analyze(token: str) -> Analysis:
    """The analyser's readings of ``token``, or else those of an old form."""
    token = fold(token.strip())
    found = analyzer().analyze(token)
    bare = token.replace(ZWNJ, "")
    if found.readings or (bare != token and analyzer().analyze(bare).readings):
        return found
    fired = _rules(bare)
    if not fired and bare.startswith("ب") and len(bare) > 4:   # بگفتا، بدیدمی
        fired = [("be_" + rule, form) for rule, form in _rules(bare[1:]) if rule in ("past_a", "continuous_i", "st_perfect")]
    if fired and fired[0][0] not in ("short_copula", "optative") and _word(bare):
        return Analysis(token, (), "old_form_or_word")
    readings = []
    for rule, form in fired:
        for r in _verbal(form, "past" if rule.endswith(("continuous_i", "past_a")) else None):
            if rule == "optative" and r.mood != "subjunctive":
                continue
            r = replace(r, aspect="imperfective") if rule.endswith("continuous_i") else r
            readings.append(replace(r, token=token, rules=(*r.rules, f"old:{rule}")))
    return Analysis(token, tuple(dict.fromkeys(readings))) if readings else found


def pair(left: str, right: str) -> Analysis | None:
    """همی، می or نمی written apart from the verb after it, read as one form."""
    a, b = fold(left.strip()), fold(right.strip())
    if a not in ("همی", "می", "نمی"):
        return None
    form = ("می" if a == "همی" else a) + ZWNJ + b
    rule = "hami_apart" if a == "همی" else "mi_apart"
    found = _finite(form)
    if not found and a == "همی":
        found = [replace(r, aspect="imperfective") for r in _finite(b)]
    if not found:
        return None
    wine = a == "می" and any(r.lemma in WINE for r in found)
    return Analysis(f"{left} {right}", tuple(replace(r, token=f"{left} {right}", rules=(*r.rules, f"old:{rule}", *(("wine_possible",) if wine else ())))
                                             for r in found))
