import pytest

from ghazal_nlp import verb_old


@pytest.mark.parametrize("token,lemma,rule,features", [
    ("بگفت", "گفتن", "old:be_past", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("رفتمی", "رفتن", "old:continuous_i", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
    ("شنیدستم", "شنیدن", "old:st_perfect", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
    ("همی‌گوید", "گفتن", "old:hami", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("گفتا", "گفتن", "old:past_a", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("بگفتا", "گفتن", "old:be_past_a", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("مپرس", "پرسیدن", "old:prohibitive_me", "Mood=Imperative"),
    ("کناد", "کردن", "old:optative", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Pos"),
    ("بیامرزاد", "آمرزیدن", "old:optative", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Pos"),
    ("مبیناد", "دیدن", "old:optative", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Neg"),
    ("بادا", "بودن", "old:optative", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Pos"),
    ("ست", "بودن", "old:short_copula", "Tense=Pres|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
])
def test_old_forms(token, lemma, rule, features):
    readings = verb_old.analyze(token).readings
    assert any(r.lemma == lemma and rule in r.rules and features in r.features() and r.token == token for r in readings)


def test_what_the_analyser_reads_is_left_alone():
    assert all(not any(s.startswith("old:") for s in r.rules) for r in verb_old.analyze("می‌رود").readings)


@pytest.mark.parametrize("token", ["بهشت", "مرو", "بچشمم", "کتاب", "جهاد", "فرهاد", "بیفتاد"])
def test_words_get_nothing(token):
    assert verb_old.analyze(token).readings == ()


def test_pairs():
    hami = verb_old.pair("همی", "رفت").readings
    assert hami and all(r.lemma == "رفتن" and r.aspect == "imperfective" and "old:hami_apart" in r.rules for r in hami)
    assert {r.lemma for r in verb_old.pair("نمی", "دانم").readings} == {"دانستن"}
    assert all("wine_possible" in r.rules for r in verb_old.pair("می", "خورد").readings)
    assert not any("wine_possible" in r.rules for r in verb_old.pair("می", "رود").readings)
    assert verb_old.pair("دل", "رفت") is None
