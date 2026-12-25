import pytest

from ghazal_nlp import verb, verb_old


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
    ("بیامد", "آمدن", "old:be_past", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("بیفتادند", "افتادن", "old:be_past", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur|Polarity=Pos"),
    ("رفتمانی", "رفتن", "old:continuous_i", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=1|Number=Plur|Polarity=Pos"),
    ("نگفتتانی", "گفتن", "old:continuous_i", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=2|Number=Plur|Polarity=Neg"),
    ("بدانندی", "دانستن", "old:present_i", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Plur|Polarity=Pos"),
    ("بندانی", "دانستن", "old:be_n", "Tense=Pres|Mood=Indicative|Person=2|Number=Sing|Polarity=Neg"),
    ("می‌برود", "رفتن", "old:mi_be", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("میازار", "آزردن", "old:prohibitive_me", "Mood=Imperative"),
    ("مشنواد", "شنیدن", "old:optative", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Neg"),
    ("نیارست", "یارستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Neg"),
    ("اندرآمد", "اندرآمدن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("هاگرفتند", "هاگرفتن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur|Polarity=Pos"),
    ("فراکردم", "فراکردن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
    ("فرونگرم", "فرونگریستن", "old:verb", "Tense=Pres|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
    ("اندرفکندند", "اندرفکندن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur|Polarity=Pos"),
    ("هادهد", "هادادن", "old:verb", "Tense=Pres|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("فانرسد", "فارسیدن", "old:verb", "Tense=Pres|Mood=Indicative|Person=3|Number=Sing|Polarity=Neg"),
    ("برجست", "برجستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("فرازمی‌آورد", "فرازآوردن", "old:verb", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("وابنشیند", "وانشستن", "old:verb", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing|Polarity=Pos"),
    ("وانهاد", "وانهادن", "verb:living", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("می‌قاپد", "قاپیدن", "verb:living", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("خستند", "خستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("یارستم", "یارستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Sing"),
    ("بیارست", "یارستن", "old:be_past", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing"),
    ("یارستند", "یارستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("مولیدند", "مولیدن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("کفتند", "کفتن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("می‌سختند", "سختن", "old:verb", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=3|Number=Plur"),
    ("می‌شگفت", "شگفتن", "old:verb", "Tense=Past|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing"),
    ("نبشت", "نبشتن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing"),
    ("کافتند", "کافتن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("اوباشت", "اوباشتن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing"),
    ("خسپد", "خسپیدن", "old:verb", "Tense=Pres|Mood=Indicative|Person=3|Number=Sing"),
    ("بزیود", "زیستن", "old:verb", "Tense=Pres|Mood=Subjunctive|Person=3|Number=Sing"),
    ("آوریدند", "آوردن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("رفتیمان", "رفتن", "old:double_ending", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Plur"),
    ("رفتندشان", "رفتن", "old:double_ending", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Plur"),
    ("ابرخاست", "ابرخاستن", "old:verb", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing"),
    ("نامده", "آمدن", "old:na_for_nia", "VerbForm=Part"),
    ("می‌صرفد", "صرفیدن", "verb:living", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing"),
    ("توپید", "توپیدن", "verb:living", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing"),
    ("قاپید", "قاپیدن", "verb:living", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("ست", "بودن", "old:short_copula", "Tense=Pres|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
])
def test_old_forms(token, lemma, rule, features):
    readings = verb_old.analyze(token).readings
    assert any(r.lemma == lemma and rule in r.rules and features in r.features() and r.token == token for r in readings)


def test_vowel_marks_are_no_bar():
    assert verb_old.analyze("بُگفت") == verb_old.analyze("بگفت")


def test_what_the_analyser_reads_is_left_alone():
    assert all(not any(s.startswith("old:") for s in r.rules) for r in verb_old.analyze("می‌رود").readings)


@pytest.mark.parametrize("token", ["بهشت", "مرو", "بچشمم", "کتاب", "جهاد", "فرهاد", "بنده", "مردمانی", "گفتمانی",
                                   "هلندی", "شدیدی", "بن‌رود", "بم‌گذار", "مین‌گذاری", "خسته‌اند", "گندم", "ترشی", "بازخورد", "بازنگری", "برجسته‌اند", "فارسی", "فارسند", "هاشم", "فروشکست", "سخت", "کافت", "شگفتند", "نخستند", "یارست", "خستم", "کفت", "دیدیمان", "بگفته", "مردِ"])
def test_words_get_nothing(token):
    assert verb_old.analyze(token).readings == ()


@pytest.mark.parametrize("token,rule,person", [("گفتی", "old:continuous_i", 3), ("بپرسید", "old:be_past", 3), ("نیستی", "old:budan", 3),
                                               ("آورید", "old:verb", 3), ("سوزید", "old:verb", 3), ("بشنوید", "old:be_past", 3)])
def test_the_old_reading_comes_after_todays(token, rule, person):
    today, both = verb.analyzer().analyze(token).readings, verb_old.analyze(token).readings
    assert both[:len(today)] == today
    assert [(r.person, r.number) for r in both[len(today):] if rule in r.rules] == [(person, "sing")] and len(both) == len(today) + 1


@pytest.mark.parametrize("tokens,lemma,construction,person,voice,rule", [
    ("بگرفته بود", "گرفتن", "past_perfect", 3, "active", "old:be_past"),
    ("گفته آمد", "گفتن", "passive", 3, "passive", "old:passive_amadan"),
    ("گفته آمده است", "گفتن", "perfect", 3, "passive", "old:passive_amadan"),
    ("خواهد کردن", "کردن", "future", 3, "active", "old:full_infinitive"),
    ("بخواهم رفت", "رفتن", "future", 1, "active", "old:be_future"),
    ("فراز رسیده است", "فرازرسیدن", "perfect", 3, "active", "old:verb"),
    ("فرو نخواهد ایستاد", "فروایستادن", "future", 3, "active", "old:verb"),
    ("کرده بودمی", "کردن", "past_perfect", 1, "active", "old:continuous_i"),
])
def test_old_constructions(tokens, lemma, construction, person, voice, rule):
    assert any((c.lemma, c.construction, c.person, c.voice) == (lemma, construction, person, voice) and rule in c.rules
               and c.tokens == tuple(tokens.split()) for c in verb_old.constructions(*tokens.split()))


def test_todays_constructions_are_kept():
    for tokens in ("رفته بود", "گفته شد", "خواهد رفت", "باید گفت", "دیده شده بوده است"):
        words = tokens.split()
        assert verb_old.constructions(*words) == verb.constructions(*map(verb.analyzer().analyze, words))
    assert not any(c.rules for words in (("ایستاده", "آمد"), ("باید", "کردن"), ("بخواهد", "شکست"), ("خسته", "بود"), ("در", "گذشته", "است")) for c in verb_old.constructions(*words))


def test_pairs_keep_todays_reading_first():
    readings = verb_old.pair("می", "آورید").readings
    assert [(r.tense, "old:verb" in r.rules) for r in readings] == [("present", False), ("past", True)]


def test_pairs():
    hami = verb_old.pair("همی", "رفت").readings
    assert hami and all(r.lemma == "رفتن" and r.aspect == "imperfective" and "old:hami_apart" in r.rules for r in hami)
    assert {r.lemma for r in verb_old.pair("نمی", "دانم").readings} == {"دانستن"}
    assert all("wine_possible" in r.rules for r in verb_old.pair("می", "خورد").readings)
    assert not any("wine_possible" in r.rules for r in verb_old.pair("می", "رود").readings)
    assert verb_old.pair("دل", "رفت") is None
    assert any("old:mi_be" in r.rules and r.person == 3 for r in verb_old.pair("می", "برود").readings)
    assert {r.polarity for r in verb_old.pair("می", "نگویند").readings} == {"neg"}
    assert [(r.person, r.number) for r in verb_old.pair("همی", "خواندندی").readings] == [(3, "plur")]
    assert {r.lemma for r in verb_old.pair("برهمی", "گشت").readings} == {"برگشتن"}
    assert verb_old.pair("فراهمی", "زیستی") is None
