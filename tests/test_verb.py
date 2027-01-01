import glob

import pytest

from ghazal_nlp import verb_eval
from ghazal_nlp.verb import ZWNJ, Analyzer, Stems, Reading, Verb, analyzer, constructions, groups

A = analyzer()


def lemmas(token):
    return {r.lemma for r in A.analyze(token).readings}


@pytest.mark.parametrize("token,lemma,features", [
    ("می‌روم", "رفتن", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
    ("نمی‌گوید", "گفتن", "Tense=Pres|Aspect=Imp|Mood=Indicative|Person=3|Number=Sing|Polarity=Neg"),
    ("رفت", "رفتن", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"),
    ("نرفتم", "رفتن", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Sing|Polarity=Neg"),
    ("بروم", "رفتن", "Tense=Pres|Mood=Subjunctive|Person=1|Number=Sing|Polarity=Pos"),
    ("رفته‌ام", "رفتن", "Tense=Past|Aspect=Perf|Mood=Indicative|Person=1|Number=Sing|Polarity=Pos"),
])
def test_readings(token, lemma, features):
    assert any(r.lemma == lemma and r.features() == features for r in A.analyze(token).readings)


def test_what_it_refuses():
    assert all(r.person == 3 and r.number == "sing" for r in A.analyze("می‌گوید").readings)
    assert {"شدن", "شستن"} <= lemmas("می‌شود")
    assert A.analyze("کتاب").abstention == "unknown_stem"
    assert A.analyze("").abstention == "empty"
    assert A.analyze("می‌توان").readings and A.analyze("نمی‌توان").readings
    assert not A.analyze("توان").readings and not A.analyze("می‌نوش").readings
    assert all("آوردن" in lemmas(t) for t in ("می‌آرد", "آرد", "می‌آورد"))
    for form, lemma in (("می‌باید", "بایستن"), ("می‌نهد", "نهادن"), ("می‌بارد", "باریدن"), ("می‌چکد", "چکیدن")):
        assert lemma in lemmas(form)


@pytest.mark.parametrize("infinitive,kwargs,expected", [
    ("رفتن", dict(person=1), "می‌روم"),
    ("رفتن", dict(tense="past", number="plur"), "رفتند"),
    ("رفتن", dict(tense="past", person=1, aspect="imperfective"), "می‌رفتم"),
    ("گفتن", dict(), "می‌گوید"),
    ("گفتن", dict(mood="imperative", person=2), "بگو"),
    ("دیدن", dict(polarity="neg"), "نمی‌بیند"),
    ("برداشتن", {}, "برمی‌دارد"),
    ("بازگشتن", dict(tense="past", number="plur"), "بازگشتند"),
    ("برداشتن", dict(tense="past", polarity="neg"), "برنداشت"),
    ("بازگشتن", dict(mood="subjunctive", polarity="neg"), "بازنگردد"),
    ("برداشتن", dict(mood="imperative", person=2), "بردار"),
    ("کردن", dict(tense="past", aspect="imperfective_perfect", person=1), "می‌کرده‌ام"),
    ("رفتن", dict(tense="past", aspect="perfect", person=1), "رفته‌ام"),
    ("رفتن", dict(tense="past", aspect="perfect", person=1, polarity="neg"), "نرفته‌ام"),
    ("آمدن", dict(tense="past", aspect="perfect", person=1), "آمده‌ام"),
    ("آمدن", dict(tense="past", aspect="perfect", person=3, number="plur", polarity="neg"), "نیامده‌اند"),
    ("انداختن", dict(tense="past", aspect="perfect", person=2, polarity="neg"), "نینداخته‌ای"),
    ("برداشتن", dict(tense="past", aspect="perfect", person=1, number="plur", polarity="neg"), "برنداشته‌ایم"),
    ("برآمدن", dict(mood="imperative", person=2), "برآ"),
    ("برآمدن", dict(mood="subjunctive", number="plur"), "برآیند"),
    ("برآوردن", dict(mood="imperative", person=2), "برآور"),
    ("بازایستادن", dict(mood="imperative", person=2), "بازایست"),
    ("بازیافتن", dict(mood="imperative", person=2), "بازیاب"),
])
def test_conjugation_round_trips(infinitive, kwargs, expected):
    assert A.conjugate(infinitive, **kwargs) == expected
    assert infinitive in lemmas(expected)


def test_generation():
    assert A.conjugate("رفتن", person=4) is None
    assert A.conjugate("گفتن", tense="past", mood="subjunctive") is None
    assert A.conjugate("گفتن", mood="imperative", person=3) is None
    assert A.conjugate("رفتن", aspect="imperfective_perfect") is None and A.conjugate("رفتن", aspect="perfect") is None
    assert A.conjugate("رفتن", tense="past", aspect="perfect") == "رفته است"
    assert A.conjugate("برگشتن", tense="past", aspect="perfect", polarity="neg") == "برنگشته است"
    for token in "رفتم نرفت می‌رفتید رفته‌ام نیامده‌ایم می‌رفته‌ام می‌روم نمی‌روند بروم برو".split():
        assert token in {A.conjugate(r.lemma, tense=r.tense, mood=r.mood, aspect=r.aspect, person=r.person, number=r.number,
                                     polarity=r.polarity) for r in A.analyze(token).readings}
    assert A.conjugate("گفتن", mood="subjunctive", aspect="imperfective") is None
    for person in (1, 2, 3):
        for number in ("sing", "plur"):
            form = A.conjugate("رفتن", tense="past", person=person, number=number)
            assert any(r.lemma == "رفتن" and (r.person, r.number) == (person, number) for r in A.analyze(form).readings)


@pytest.mark.parametrize("token,lemma,tense,polarity", [
    ("برمی‌دارد", "برداشتن", "present", "pos"), ("می‌بردارد", "برداشتن", "present", "pos"),
    ("درنمی‌آورد", "درآوردن", "past", "neg"), ("نمی‌درآورد", "درآوردن", "past", "neg"),
    ("بازمی‌گشت", "بازگشتن", "past", "pos"), ("می‌بازگردد", "بازگشتن", "present", "pos"),
    ("برداشت", "برداشتن", "past", "pos"), ("بازگشتند", "بازگشتن", "past", "pos"),
    ("برنداشت", "برداشتن", "past", "neg"), ("بازنگردد", "بازگشتن", "present", "neg"),
    ("درمی‌گذرد", "درگذشتن", "present", "pos"), ("برمی‌خورد", "برخوردن", "present", "pos"),
    ("سرمی‌برد", "سربریدن", "present", "pos"), ("فرو‌رفت", "فرورفتن", "past", "pos"),
])
def test_preverbs(token, lemma, tense, polarity):
    rs = [r for r in A.analyze(token).readings if (r.lemma, r.tense, r.polarity) == (lemma, tense, polarity)]
    assert rs and all(r.preverb and r.base_lemma and r.rules[-1].startswith("separable_preverb") for r in rs)


@pytest.mark.parametrize("infinitive,past,present,participle", [
    ("وارفتن", "وارفت", "وامی‌رود", "وارفته"), ("وررفتن", "وررفت", "ورمی‌رود", "وررفته"),
    ("ورآمدن", "ورآمد", "ورمی‌آید", "ورآمده"), ("فراخواندن", "فراخواند", "فرامی‌خواند", "فراخوانده"),
    ("سررسیدن", "سررسید", "سرمی‌رسد", "سررسیده"), ("پیش‌آمدن", "پیش‌آمد", "پیش‌می‌آید", "پیش‌آمده"),
    ("پیش‌بردن", "پیش‌برد", "پیش‌می‌برد", "پیش‌برده"), ("پس‌دادن", "پس‌داد", "پس‌می‌دهد", "پس‌داده"),
    ("پس‌گرفتن", "پس‌گرفت", "پس‌می‌گیرد", "پس‌گرفته"),
])
def test_preverb_verbs_of_a_structural_grammar(infinitive, past, present, participle):
    assert all(infinitive in lemmas(t) for t in (past, present, participle, past.replace(ZWNJ, "")))
    assert A.conjugate(infinitive, tense="past") == past and A.conjugate(infinitive) == present
    assert A.conjugate(infinitive.replace(ZWNJ, "")) == present


def test_preverb_ambiguity_and_omitted_b():
    assert {r.tense for r in A.analyze("درمی‌آورد").readings if r.lemma == "درآوردن"} == {"past", "present"}
    assert lemmas("بازمی‌گردد") == {"بازگردیدن", "بازگشتن"}
    assert any(r.mood == "imperative" and r.lemma == "برداشتن" for r in A.analyze("بردار").readings)
    assert any(r.mood == "subjunctive" and r.lemma == "برداشتن" for r in A.analyze("بردارد").readings)


@pytest.mark.parametrize("token", [
    "در", "بر", "در خانه", "بر میز", "در می‌خواند", "بر می‌خواند", "درکشتن", "درداشتن", "سرکشتن", "بازکشتن",
    "درمی‌خواند", "برمی‌پژوهد", "وامی‌نویسد", "برمی‌ناشناختهد", "می‌ناشناخته", "نمی‌ناشناخته",
    "بایدن", "درایدن", "می‌بایدن", "درمی‌بایدن", "بر‌می‌‌دارد", "بر می‌دارد",
    "پائین", "آئین", "توانائی", "ام", "ای", "ایم", "اید", "اند", "ای ساقی", "خانه ای",
])
def test_abstains(token):
    assert not A.analyze(token).readings


@pytest.mark.parametrize("token", ["دریا", "دریای", "برفت", "برفتند", "دریاورید", "برنداز"])
def test_a_preverb_does_not_license_prefix_alternates(token):
    assert not any(r.preverb for r in A.analyze(token).readings)


@pytest.mark.parametrize("token,lemma", [
    ("بیا", "آمدن"), ("نیا", "آمدن"), ("درنیا", "درآمدن"), ("درنیاورید", "درآوردن"), ("دربیاورید", "درآوردن"),
    ("برنفتد", "برافتادن"), ("برمی‌فتد", "برافتادن"), ("می‌برفتد", "برافتادن"),
    ("بازداشت", "بازداشتن"), ("دریافت", "دریافتن"), ("درخواست", "درخواستن"), ("درآمد", "درآمدن"),
    ("بازگشت", "بازگشتن"), ("درگذشت", "درگذشتن"), ("درمان", "درماندن"),
])
def test_prefixed_alternates_and_nominal_homographs(token, lemma):
    assert lemma in lemmas(token)


def test_alternates_need_a_prefix():
    simple = Analyzer(preverbs=())
    assert not simple.analyze("یای").readings
    assert {r.lemma for r in simple.analyze("فتند").readings} == {"فتادن"}
    assert all(simple.analyze(t).readings for t in ("نیای", "نفتند", "گویید", "هستم"))
    assert Analyzer(Stems([Verb("test", ("test-past",), ("یا",))]), preverbs=()).analyze("یای").readings


@pytest.mark.parametrize("token,lemma", [
    ("بروید", "رفتن"), ("نروید", "رفتن"), ("بگویید", "گفتن"), ("برآورید", "برآوردن"),
    ("بردارید", "برداشتن"), ("درنیاورید", "درآوردن"), ("بازنگردید", "بازگشتن"),
])
def test_plural_imperative(token, lemma):
    rs = [r for r in A.analyze(token).readings if r.lemma == lemma and (r.person, r.number) == (2, "plur")]
    assert {r.mood for r in rs} >= {"imperative", "subjunctive"} and all(r.tense == "present" for r in rs)
    assert any("imperative" in r.rules for r in rs if r.mood == "imperative")


@pytest.mark.parametrize("token", ["می‌روید", "نمی‌روید", "برمی‌آورید", "نمی‌برآورید", "بگوید"])
def test_no_plural_imperative_after_mi_or_glide(token):
    assert not any(r.mood == "imperative" for r in A.analyze(token).readings)


@pytest.mark.parametrize("token,lemma,polarity", [
    ("رفته", "رفتن", "pos"), ("دانسته", "دانستن", "pos"), ("نرفته", "رفتن", "neg"), ("ندانسته", "دانستن", "neg"),
    ("گفته", "گفتن", "pos"), ("نگفته", "گفتن", "neg"), ("نوشته", "نوشتن", "pos"), ("بسته", "بستن", "pos"),
    ("خندیده", "خندیدن", "pos"), ("خوانده", "خواندن", "pos"), ("برداشته", "برداشتن", "pos"),
    ("برنداشته", "برداشتن", "neg"), ("فروریخته", "فروریختن", "pos"), ("فرونریخته", "فروریختن", "neg"),
    ("فرو‌ریخته", "فروریختن", "pos"),
])
def test_participles_leave_agreement_open(token, lemma, polarity):
    r, = [r for r in A.analyze(token).readings if r.lemma == lemma and r.verb_form == "participle"]
    assert (r.stem_type, r.tense, r.aspect, r.polarity, r.person, r.number) == ("past", "past", "perfect", polarity, None, None)
    assert "VerbForm=Part" in r.features() and "Person=" not in r.features() and "past_participle" in r.rules


@pytest.mark.parametrize("token,lemma,polarity", [
    ("می‌دانسته", "دانستن", "pos"), ("می‌بوده", "بودن", "pos"), ("نمی‌کرده", "کردن", "neg"),
    ("می‌شده", "شدن", "pos"), ("بازمی‌گشته", "بازگشتن", "pos"), ("می‌بازگشته", "بازگشتن", "pos"),
])
def test_mi_participles(token, lemma, polarity):
    r = next(r for r in A.analyze(token).readings if r.lemma == lemma)
    assert (r.aspect, r.verb_form, r.polarity, r.person, r.number) == ("imperfective_perfect", "participle", polarity, None, None)
    assert "Construction=ImperfectivePerfect" in r.features() and "mi_participle" in r.rules


@pytest.mark.parametrize("token", ["خانه", "خنده", "ناشناخته‌ه", "گفتهه", "بگفته", "بنرفته", "برکشته", "سرکشته", "بر داشته"])
def test_no_participle_without_a_known_past_stem(token):
    assert not any(r.verb_form == "participle" for r in A.analyze(token).readings)


def test_participles_keep_their_homographs():
    rs = A.analyze("برده").readings
    assert any(r.lemma == "بردن" and r.verb_form == "participle" for r in rs)
    assert any(r.lemma == "بردادن" and r.mood == "imperative" for r in rs)
    rs = Analyzer(Stems([Verb("part", ("آزمود",), ("آزما",)), Verb("finite", ("آزموده",), ("تست",)),
                           Verb("imperative", ("آزمودید",), ("آزموده",))]), preverbs=()).analyze("نآزموده").readings
    assert {"part", "finite", "imperative"} <= {r.lemma for r in rs}
    rs = Analyzer(Stems([Verb("الف", ("آزمود",), ("آزما",)), Verb("بیتا", ("آزموده",), ("تست",))]), preverbs=()).analyze("می‌آزموده").readings
    assert {r.verb_form for r in rs} == {"participle", None}
    assert not Analyzer(Stems(), preverbs=()).analyze("رفته").readings
    assert not Analyzer(preverbs=()).analyze("برداشته").readings


def test_perfects():
    r = next(r for r in A.analyze("نمی‌کرده‌ایم").readings if r.lemma == "کردن")
    assert (r.aspect, r.person, r.number, r.verb_form) == ("imperfective_perfect", 1, "plur", "finite")
    assert A.analyze("کرده‌ایم").readings[0].aspect == "perfect"
    for token, aspect, person, number in (("می‌رفته", "imperfective_perfect", None, None), ("رفته‌ام", "perfect", 1, "sing"),
                                          ("برنداشته‌اید", "perfect", 2, "plur")):
        assert all((r.aspect, r.person, r.number) == (aspect, person, number) for r in A.analyze(token).readings)


@pytest.mark.parametrize("token", ["برفت", "بگفت", "بدید", "بهشت", "بکرد"])
def test_no_b_past(token):
    assert not any(r.tense == "past" and r.verb_form == "finite" and r.stem != token for r in A.analyze(token).readings)


@pytest.mark.parametrize("text,kind,aspect,mood,person", [
    ("می‌گردیده باش", "perfect_imperative", "imperfective_perfect", "imperative", 2),
    ("می‌بوده باشد", "perfect_subjunctive", "imperfective_perfect", "subjunctive", 3),
    ("رفته بود", "past_perfect", "perfect", "indicative", 3),
    ("رفته باشد", "perfect_subjunctive", "perfect", "subjunctive", 3),
    ("رفته است", "perfect", "perfect", "indicative", 3),
    ("خواهد رفت", "future", None, "indicative", 3),
    ("گفته شد", "passive", "perfective", "indicative", 3),
    ("گفته می‌شد", "passive", "imperfective", "indicative", 3),
    ("نرفته بودم", "past_perfect", "perfect", "indicative", 1),
    ("گفته باشند", "perfect_subjunctive", "perfect", "subjunctive", 3),
    ("خواهم بازگشت", "future", None, "indicative", 1),
])
def test_constructions(text, kind, aspect, mood, person):
    r = next(r for r in constructions(*(A.analyze(t) for t in text.split())) if r.construction == kind)
    assert (r.aspect, r.mood, r.person, r.voice) == (aspect, mood, person, "passive" if kind == "passive" else "active")


def test_construction_limits():
    assert not A.analyze("باش").readings and [r.rules for r in A.analyze("است").readings] == [("copula",)]
    assert {r.mood for r in A.analyze("باشد").readings} == {"indicative", "subjunctive"}
    assert not constructions(A.analyze("رفته‌است"), A.analyze("بود"))
    assert {r.mood for r in constructions(A.analyze("رفته"), A.analyze("باشید"))} == {"subjunctive", "imperative"}
    r, = constructions(A.analyze("نخواهیم"), A.analyze("رفت"))
    assert (r.polarity, r.person, r.number, r.components[0].lemma, r.components[1].lemma) == ("neg", 1, "plur", "خواستن", "رفتن")
    r, = constructions(A.analyze("نرفته"), A.analyze("نباشد"))
    assert r.component_polarities == ("neg", "neg")
    assert any(r.lemma == "فرونشستن" for r in constructions(A.analyze("فرونشسته"), A.analyze("بود")))
    for text in ("خانه است", "رفته مردم", "خواهد رفتند", "خواهد برفت", "می‌خواهد رفت", "خواهد نرفت", "خواسته رفت"):
        assert not constructions(*(A.analyze(t) for t in text.split()))
    for separator in ("", "، ", ". ", " و "):
        assert not constructions(A.analyze("رفته"), A.analyze("بود"), separator=separator)


def test_inventory():
    assert len(A.stems) == 327 and "برداشتن" not in A.stems.by_infinitive
    r = Reading("رفت", "رفتن", "رفت", "past", "past", "perfective", "indicative", 3, "sing", "pos")
    assert r.features() == "Tense=Past|Aspect=Perf|Mood=Indicative|Person=3|Number=Sing|Polarity=Pos"


def test_ud_scoring(tmp_path):
    path = tmp_path / "t.conllu"
    path.write_text("1\tمی‌روم\tرفت#رو\tVERB\t_\tNumber=Sing|Person=1|Tense=Pres\t0\troot\t_\t_\n"
                    "2\tکتاب\tکتاب\tNOUN\t_\t_\t1\tobj\t_\t_\n3\tاست\tاست\tAUX\t_\tTense=Pres\t1\tcop\t_\t_\n", encoding="utf-8")
    r = verb_eval.evaluate([path], A)
    assert (r["verbs"], r["analysed"], r["lemma_among_readings"], r["features_when_analysed"]) == (2, 1.0, 0.5, 1.0)
    assert r["mi_words"] == 1 and r["mi_analysed"] == 1.0


@pytest.mark.parametrize("form,lemma,person,number", [
    ("بیاید", "آمدن", 3, "sing"), ("بیایم", "آمدن", 1, "sing"), ("بیایید", "آمدن", 2, "plur"), ("نیامد", "آمدن", 3, "sing"),
    ("بیفتد", "افتادن", 3, "sing"), ("نینداخت", "انداختن", 3, "sing"), ("بیاورد", "آوردن", 3, "sing"),
    ("درنیامد", "درآمدن", 3, "sing"),
])
def test_the_glide_after_b_and_n(form, lemma, person, number):
    assert (lemma, person, number) in {(r.lemma, r.person, r.number) for r in A.analyze(form).readings}
    assert not any(r.person == 2 and r.number == "plur" for r in A.analyze("بیاید").readings)


@pytest.mark.parametrize("infinitive,kwargs,expected", [
    ("آمدن", {"mood": "subjunctive", "person": 1}, "بیایم"), ("آمدن", {"mood": "imperative", "person": 2}, "بیا"),
    ("آمدن", {"mood": "imperative", "person": 2, "number": "plur"}, "بیایید"),
    ("انداختن", {"mood": "imperative", "person": 2}, "بینداز"), ("آمدن", {"tense": "past", "polarity": "neg"}, "نیامد"),
])
def test_generation_writes_the_glide(infinitive, kwargs, expected):
    assert A.conjugate(infinitive, **kwargs) == expected


@pytest.mark.parametrize("written,lemma", [
    ("میرود", "رفتن"), ("نمیخواهد", "خواستن"), ("دانستهاند", "دانستن"), ("مي‌رود", "رفتن"), ("ﻣﻲ‌رود", "رفتن"),
])
def test_other_encodings_and_a_missing_zwnj(written, lemma):
    assert lemma in lemmas(written)


@pytest.mark.parametrize("form,lemma,mood,person,number", [
    ("میشه", "شدن", "indicative", 3, "sing"), ("کنه", "کردن", "subjunctive", 3, "sing"), ("داره", "داشتن", "indicative", 3, "sing"),
    ("میاد", "آمدن", "indicative", 3, "sing"), ("اومدم", "آمدن", "indicative", 1, "sing"), ("میگم", "گفتن", "indicative", 1, "sing"),
    ("نمیدونم", "دانستن", "indicative", 1, "sing"), ("کنین", "کردن", "subjunctive", 2, "plur"), ("میره", "رفتن", "indicative", 3, "sing"),
])
def test_colloquial(form, lemma, mood, person, number):
    rs = A.analyze(form).readings
    assert (lemma, mood, person, number) in {(r.lemma, r.mood, r.person, r.number) for r in rs}
    assert all("colloquial" in r.rules for r in rs)


def test_colloquial_only_when_formal_fails():
    assert not any("colloquial" in r.rules for r in A.analyze("می‌رود").readings)
    assert not A.analyze("یاد").readings and not A.analyze("یار").readings


@pytest.mark.parametrize("token", ["درون", "پایین", "دم", "آن", "دین", "ده", "گردن", "فرمان"])
def test_a_common_word_is_no_bare_spoken_verb(token):
    assert not A.analyze(token).readings


@pytest.mark.parametrize("form,lemma", [("میدم", "دادن"), ("بدن", "دادن"), ("میان", "آمدن"), ("بیان", "آمدن"),
                                        ("کنن", "کردن"), ("باشین", "بودن"), ("دارن", "داشتن"), ("می‌دمد", "دمیدن"),
                                        ("بدم", "دمیدن"), ("می‌درون", "درودن"), ("روی", "رفتن")])
def test_the_verbs_beside_them_stay(form, lemma):
    assert lemma in lemmas(form)


SPOKEN_PRESENT = {
    "رفتن": "رم ری ره ریم رین رید رن", "دادن": "دم دی ده دیم دین دید دن", "گفتن": "گم گی گه گیم گین گید گن",
    "شدن": "شم شی شه شیم شین شید شن", "خواستن": "خوام خوای خواد خوایم خواین خواید خوان",
    "توانستن": "تونم تونی تونه تونیم تونین تونید تونن", "دانستن": "دونم دونی دونه دونیم دونین دونید دونن",
    "گذاشتن": "ذارم ذاری ذاره ذاریم ذارین ذارید ذارن", "نشستن": "شینم شینی شینه شینیم شینین شینید شینن",
    "ایستادن": "وایسم وایسی وایسه وایسیم وایسین وایسید وایسن",
}


@pytest.mark.parametrize("lemma", SPOKEN_PRESENT)
def test_every_person_of_a_spoken_present(lemma):
    for form in SPOKEN_PRESENT[lemma].split():
        for prefix in ("می", "نمی", "می‌", "نمی‌", "ب", "ن"):
            if (prefix + form) not in ("بخوان", "نخوان"):
                assert lemma in lemmas(prefix + form), prefix + form


@pytest.mark.parametrize("lemma,forms", [
    ("رفتن", "برو نرو"), ("آمدن", "میام میای میاد میایم میاین میان نمیام بیام بیاد بیاین بیان نیاد نیومد نیومدم نمیومدن بیا نیا"),
    ("آوردن", "میارم میاره میارن نمیارم بیارم بیاره بیارین بیارن نیاره بیار نیار اوردم اورد میاورد"),
    ("ایستادن", "وایسا واینسا وایستا وایسادم وایساد وایسادن وایساده واینساد وایمیسم وایمیسه وامیسه وای‌می‌سه نمی‌ایستم وایمیسادم وایسین وایسن"),
    ("پاشدن", "پاشو پاشم پاشی پاشه پاشیم پاشین پاشن پاشدم پاشد پاشدیم پاشده پامیشم پامی‌شه پانمیشه پانشو پانشد"),
    ("برگشتن", "برمیگردم برمی‌گرده برگرده"),
])
def test_everyday_spoken_forms(lemma, forms):
    assert [f for f in forms.split() if lemma not in lemmas(f)] == []


def test_a_spoken_reading_stands_beside_the_formal_ones():
    assert {"بردن", "بریدن", "رفتن"} <= lemmas("بریم") and lemmas("بدم") == {"دمیدن", "دادن"} and lemmas("ندید") == {"دیدن", "دادن"}
    assert any(r.mood == "imperative" and r.lemma == "رفتن" for r in A.analyze("برین").readings)
    for form, lemma in (("می‌شد", "شدن"), ("می‌بردند", "بردن"), ("بخوان", "خواندن"), ("پسندید", "پسندیدن"), ("می‌خواند", "خواندن"), ("درمی‌آید", "درآمدن")):
        assert lemmas(form) == {lemma} and not any("colloquial" in r.rules for r in A.analyze(form).readings)
    for token in ("وارد", "بازار", "درباره", "دربار", "وایس", "ناورد"):
        assert not A.analyze(token).readings


@pytest.mark.parametrize("form,first", [("بریم", "رفتن"), ("میرم", "رفتن"), ("برین", "رفتن"), ("نرید", "رفتن"), ("بدم", "دادن"),
                                        ("پاشم", "پاشدن"), ("ندید", "دیدن"), ("برید", "بردن"), ("بخوان", "خواندن")])
def test_which_of_two_verbs_comes_first(form, first):
    assert A.analyze(form).readings[0].lemma == first


COVERAGE_VERBS = """
انجامیدن کندن گستردن زادن نهفتن سودن آشفتن آرامیدن آرمیدن شکافتن شکافیدن ستیزیدن چاپیدن
هراسیدن لنگیدن دوشیدن لرزاندن چرخاندن تکاندن تکانیدن سگالیدن سزیدن شایستن شاییدن پژمردن
افسردن آگندن سرشتن سفتن فتادن اوفتادن افراشتن گماردن گذاردن دراندن درانیدن شوراندن
نمایاندن گستراندن چشاندن ریسیدن آغشتن خمیدن گاییدن ریدن ماسیدن تراویدن آغازیدن آکندن آختن
رشتن مانستن شیفتن تاباندن روفتن گریاندن جهاندن فرهیختن انباشتن برشتن
برافراشتن برآشفتن فرونشستن بازشناختن بازنشستن وابستن وارستن فروماندن برساختن برنوشتن
بازستاندن فروفرستادن برفکندن فروبردن فراستاندن بازآوردن فروخفتن درافکندن فروافتادن دربردن
چراندن خیساندن خاراندن ترکاندن خشکاندن غلتاندن
""".split()


@pytest.mark.parametrize("infinitive", COVERAGE_VERBS)
def test_coverage_round_trips(infinitive):
    for tense, mood, aspect in (("present", "indicative", None), ("present", "subjunctive", None),
                                ("present", "imperative", None), ("past", "indicative", None),
                                ("past", "indicative", "imperfective"), ("past", "indicative", "imperfective_perfect")):
        for person in (1, 2, 3):
            if mood == "imperative" and person != 2:
                continue
            for number in ("sing", "plur"):
                for polarity in ("pos", "neg"):
                    form = A.conjugate(infinitive, tense=tense, mood=mood, aspect=aspect,
                                       person=person, number=number, polarity=polarity)
                    assert form is not None
                    assert any((r.lemma, r.tense, r.mood, r.person, r.number, r.polarity)
                               == (infinitive, tense, mood, person, number, polarity)
                               and (aspect is None or r.aspect == aspect) for r in A.analyze(form).readings)


@pytest.mark.parametrize("infinitive,stem", [
    ("برآشفتن", "برآشوب"), ("برافراشتن", "برافراز"), ("درافکندن", "درافکن"),
    ("بازآوردن", "بازآور"), ("فروافتادن", "فروافت"),
])
@pytest.mark.parametrize("mood,person,number,ending", [
    ("subjunctive", 1, "sing", "م"), ("subjunctive", 2, "sing", "ی"), ("subjunctive", 3, "sing", "د"),
    ("subjunctive", 1, "plur", "یم"), ("subjunctive", 2, "plur", "ید"), ("subjunctive", 3, "plur", "ند"),
    ("imperative", 2, "sing", ""), ("imperative", 2, "plur", "ید"),
])
def test_preverb_generation_without_epenthesis(infinitive, stem, mood, person, number, ending):
    form = A.conjugate(infinitive, mood=mood, person=person, number=number)
    assert form == stem + ending
    assert any((r.lemma, r.tense, r.mood, r.person, r.number, r.polarity)
               == (infinitive, "present", mood, person, number, "pos") for r in A.analyze(form).readings)


@pytest.mark.parametrize("token,lemma", [
    ("می‌انجامد", "انجامیدن"), ("میانجامد", "انجامیدن"), ("بینجامد", "انجامیدن"),
    ("نینجامید", "انجامیدن"), ("انجامی", "انجامیدن"), ("آرد", "آوردن"), ("نیارد", "آوردن"),
    ("گستردند", "گستردن"), ("نهنبند", "نهفتن"), ("سریشند", "سرشتن"), ("سایند", "سودن"),
    ("برآشوب", "برآشفتن"), ("برافراز", "برافراشتن"), ("درافکن", "درافکندن"),
    ("بازآور", "بازآوردن"), ("فروافتد", "فروافتادن"), ("بازنشناختند", "بازشناختن"),
    ("فرونمی‌نشیند", "فرونشستن"), ("نمی‌فرونشیند", "فرونشستن"),
    ("می‌گراید", "گراییدن"), ("نپذیرفتند", "پذیرفتن"),
])
def test_coverage_readings(token, lemma):
    assert lemma in lemmas(token)


def test_coverage_keeps_ambiguity_and_limits():
    assert {"کردن", "کندن"} <= lemmas("می‌کند")
    assert {"ماندن", "مانستن"} <= lemmas("ماند")
    assert A.analyze("بینجامید").readings and all(r.tense == "present" for r in A.analyze("بینجامید").readings)
    for token in ("کتاب", "گندم", "می‌کتابد", "تولیدند", "انجامده", "انجامیدندند", "انجام می‌دهد", "کار می‌کند"):
        assert not A.analyze(token).readings


@pytest.mark.parametrize("form,lemma,tense,mood,person,number", [
    ("بگوئی", "گفتن", "present", "subjunctive", 2, "sing"), ("بیائی", "آمدن", "present", "subjunctive", 2, "sing"),
    ("می‌گوئیم", "گفتن", "present", "indicative", 1, "plur"), ("میگوئی", "گفتن", "present", "indicative", 2, "sing"),
    ("گوئید", "گفتن", "present", "indicative", 2, "plur"),
    ("بتوان", "توانستن", "present", "subjunctive", 3, "sing"), ("نتوان", "توانستن", "present", "indicative", 3, "sing"),
    ("می‌خندانیدی", "خنداندن", "past", "indicative", 2, "sing"), ("می‌خندانی", "خنداندن", "present", "indicative", 2, "sing"),
    ("پرانیدی", "پراندن", "past", "indicative", 2, "sing"), ("می‌پرانیدم", "پراندن", "past", "indicative", 1, "sing"),
    ("می‌پرانیدی", "پراندن", "past", "indicative", 2, "sing"), ("می‌شورد", "شستن", "present", "indicative", 3, "sing"),
    ("می‌جهد", "جهیدن", "present", "indicative", 3, "sing"), ("می‌کارد", "کاشتن", "present", "indicative", 3, "sing"),
])
def test_forms_of_a_structural_grammar(form, lemma, tense, mood, person, number):
    rs = {(r.lemma, r.tense, r.mood, r.person, r.number) for r in A.analyze(form).readings}
    assert (lemma, tense, mood, person, number) in rs
    assert form == "می‌شورد" or {r[0] for r in rs} == {lemma}


@pytest.mark.parametrize("form,like", [("بایستی", "باید"), ("می‌بایست", "می‌باید"), ("می‌بایستی", "می‌باید"),
                                       ("نبایستی", "نباید"), ("نمی‌بایست", "نمی‌باید"), ("نمی‌بایستی", "نمی‌باید")])
def test_variants_of_bayad(form, like):
    readings = lambda t: {(r.tense, r.aspect, r.mood, r.person, r.number, r.polarity) for r in A.analyze(t).readings if r.lemma == "بایستن"}
    assert readings(form) == readings(like) != set()


def test_bayesti_keeps_istadan():
    assert any((r.lemma, r.mood, r.person) == ("ایستادن", "subjunctive", 2) for r in A.analyze("بایستی").readings)


@pytest.mark.parametrize("text,person,number", [("رفته ام", 1, "sing"), ("رفته ای", 2, "sing"), ("رفته ایم", 1, "plur"),
                                                ("رفته اید", 2, "plur"), ("رفته اند", 3, "plur")])
def test_the_copula_is_read_after_a_participle_only(text, person, number):
    c, = constructions(*(A.analyze(t) for t in text.split()))
    assert (c.lemma, c.construction, c.person, c.number) == ("رفتن", "perfect", person, number)
    assert not constructions(A.analyze("خانه"), A.analyze(text.split()[1]))


@pytest.mark.parametrize("form,lemma", [("خندانم", "خنداندن"), ("خندانی", "خنداندن"), ("خندانند", "خنداندن"),
                                        ("پرانم", "پراندن"), ("گریانم", "گریاندن"), ("لرزانم", "لرزاندن"), ("سوزانم", "سوزاندن")])
def test_an_adjective_with_the_copula_is_read_only_as_the_verb(form, lemma):
    # «خندانم» is also "I am laughing"; the analyser has no reading for that.
    assert lemmas(form) == {lemma}
    assert {r.mood for r in A.analyze(form).readings} == {"indicative", "subjunctive"}


def test_bitavan_is_no_imperative():
    assert {r.mood for r in A.analyze("بتوان").readings} == {"subjunctive"}
    assert "hamza_spelling" in A.analyze("بگوئی").readings[0].rules


@pytest.mark.parametrize("text,lemma,kind,tense,aspect,mood,person,voice", [
    ("داشتم می‌خوردم", "خوردن", "progressive", "past", "imperfective", "indicative", 1, "active"),
    ("دارند می‌خورند", "خوردن", "progressive", "present", "imperfective", "indicative", 3, "active"),
    ("داره میره", "رفتن", "progressive", "present", "imperfective", "indicative", 3, "active"),
    ("داشته‌ام می‌خورده‌ام", "خوردن", "progressive", "past", "imperfective_perfect", "indicative", 1, "active"),
    ("داشته می‌رفته است", "رفتن", "progressive", "past", "imperfective_perfect", "indicative", 3, "active"),
    ("خورده بوده‌ام", "خوردن", "remote_past_perfect", "past", "perfect", "indicative", 1, "active"),
    ("خورده بوده است", "خوردن", "remote_past_perfect", "past", "perfect", "indicative", 3, "active"),
    ("دیده شده است", "دیدن", "perfect", "past", "perfect", "indicative", 3, "passive"),
    ("دیده می‌شده است", "دیدن", "perfect", "past", "imperfective_perfect", "indicative", 3, "passive"),
    ("دیده شده بودم", "دیدن", "past_perfect", "past", "perfect", "indicative", 1, "passive"),
    ("دیده شده باشی", "دیدن", "perfect_subjunctive", "past", "perfect", "subjunctive", 2, "passive"),
    ("دیده خواهم شد", "دیدن", "future", "future", None, "indicative", 1, "passive"),
    ("دیده شده بوده است", "دیدن", "remote_past_perfect", "past", "perfect", "indicative", 3, "passive"),
    ("افسرده گشته‌اند", "افسردن", "passive", "past", "perfect", "indicative", 3, "passive"),
    ("آشفته گردیده است", "آشفتن", "perfect", "past", "perfect", "indicative", 3, "passive"),
    ("نباید گفت", "گفتن", "impersonal", "present", None, "indicative", None, "active"),
    ("می‌شد رفت", "رفتن", "impersonal", "past", "imperfective", "indicative", None, "active"),
])
def test_tenses_of_a_school_grammar(text, lemma, kind, tense, aspect, mood, person, voice):
    c, = constructions(*(A.analyze(t) for t in text.split()))
    assert (c.lemma, c.construction, c.tense, c.aspect, c.mood, c.person, c.voice) == (lemma, kind, tense, aspect, mood, person, voice)
    assert c.tokens == tuple(text.split()) and c.polarity == ("neg" if text.startswith("ن") else "pos")


@pytest.mark.parametrize("text", ["داشتم می‌خوردی", "دارم می‌خوردم", "نداشتم می‌خوردم", "داشتم خوردم", "دیده داشت می‌شد", "داشت دیده می‌شد",
                                  "شاید رفت", "باید رفتند", "می‌تواند رفت", "شد رفت", "خانه شده است", "دیده شده خانه", "باید"])
def test_word_groups_that_are_no_tense(text):
    assert not constructions(*(A.analyze(t) for t in text.split()))


def test_three_words_need_spaces():
    assert not constructions(*(A.analyze(t) for t in "دیده شده است".split()), separator="، ")


@pytest.mark.parametrize("token", ["نام", "نان", "بام", "بان", "نای", "بای"])
def test_a_noun_is_no_spoken_amadan(token):
    assert not A.analyze(token).readings


@pytest.mark.parametrize("form", "میام میای میاد میایم میاین میان نمیام بیام بیاد بیان نیام نیاد نیومد".split())
def test_spoken_amadan_after_its_prefixes(form):
    assert "آمدن" in lemmas(form)


def test_bad_is_the_optative_of_budan():
    assert [(r.lemma, r.mood, r.person, r.rules) for r in A.analyze("باد").readings] == [("بودن", "subjunctive", 3, ("optative",))]


@pytest.mark.parametrize("form,lemma", [("می‌چربد", "چربیدن"), ("پیراسته", "پیراستن"), ("بپیراید", "پیراستن"), ("ستدند", "ستدن")])
def test_verbs_of_a_school_grammar(form, lemma):
    assert lemma in lemmas(form)


def test_a_verb_without_a_present():
    assert A.conjugate("ستدن") is None and A.conjugate("ستدن", tense="past", person=1) == "ستدم"
    assert "ستدن" not in lemmas("می‌ستاند")


def test_vowel_marks():
    read = lambda t: A.analyze(t).readings
    assert read("کُنَم") == read("کنم") and read("می‌گُفتند") == read("می‌گفتند")
    assert {(r.lemma, r.tense, r.person) for r in read("بُوَد")} == {("بودن", "present", 3)}
    assert {r.polarity for r in read("نبُوَد")} == {"neg"}
    assert {r.lemma for r in read("پرّید")} == {"پریدن"}
    assert all(read(t) == () for t in ("مردِ", "کُردی", "مَردم", "دوّم", "بُرهان", "خِرَد", "رُم"))


@pytest.mark.parametrize("token,lemma", [("بتمرگ", "تمرگیدن"), ("می‌چزاند", "چزاندن"), ("واترقیده", "واترقیدن"), ("واچرتید", "واچرتیدن")])
def test_newer_verbs(token, lemma):
    assert {r.lemma for r in A.analyze(token).readings} == {lemma}


@pytest.mark.parametrize("text,lemma,parts,tense,aspect,mood,person,voice", [
    ("باید برود", "رفتن", "modal verb", "present", None, "subjunctive", 3, "active"),
    ("شاید رفته باشد", "رفتن", "modal verb perfect", "past", "perfect", "subjunctive", 3, "active"),
    ("می‌خواهد برود", "رفتن", "modal verb", "present", "imperfective", "indicative", 3, "active"),
    ("داشت می‌رفت", "رفتن", "progressive verb", "past", "imperfective", "indicative", 3, "active"),
    ("دیدم+ش", "دیدن", "verb object", "past", "perfective", "indicative", 1, "active"),
    ("باید می‌رفتم", "رفتن", "modal verb", "past", "imperfective", "indicative", 1, "active"),
    ("نباید شسته شده باشد", "شستن", "modal verb passive perfect", "past", "perfect", "subjunctive", 3, "passive"),
    ("باید رفته بودی", "رفتن", "modal verb perfect", "past", "perfect", "indicative", 2, "active"),
    ("نتوانسته است بیاید", "آمدن", "modal perfect verb", "past", "perfect", "indicative", 3, "active"),
    ("خواهیم توانست برگردیم", "برگشتن", "future modal verb", "future", None, "indicative", 1, "active"),
    ("شاید بتوان گفت", "گفتن", "modal modal verb", "present", None, "subjunctive", None, "active"),
    ("می‌خواستم بتوانم بنویسم", "نوشتن", "modal modal verb", "past", "imperfective", "indicative", 1, "active"),
    ("باید ببینیم+ش", "دیدن", "modal verb object", "present", None, "subjunctive", 1, "active"),
    ("دیده بودم+شان", "دیدن", "verb perfect object", "past", "perfect", "indicative", 1, "active"),
    ("باید شست+ش", "شستن", "modal verb object", "present", None, "indicative", None, "active"),
    ("شسته خواهد شد", "شستن", "verb future passive", "future", None, "indicative", 3, "passive"),
    ("میخوام برم", "رفتن", "modal verb", "present", "imperfective", "indicative", 1, "active"),
    ("نخوندم+ش", "خواندن", "verb object", "past", "perfective", "indicative", 1, "active"),
])
def test_whole_groups(text, lemma, parts, tense, aspect, mood, person, voice):
    c = next(c for c in groups(*map(A.analyze, text.replace("+", "").split())) if c.lemma == lemma)
    assert (c.tense, c.aspect, c.mood, c.person, c.voice) == (tense, aspect, mood, person, voice)
    assert c.tokens == tuple(text.replace("+", " ").split()) and c.parts == tuple(parts.split())
    assert c.polarity == ("neg" if text.startswith("ن") else "pos")


@pytest.mark.parametrize("text", ["می‌خواهد بروم", "می‌خواهد رفت", "شاید رفت", "باید روند", "باید بررسی", "شاید نیازی", "می‌تواند نمونه", "می‌توانند بیان",
                                  "باید نوشته‌ای", "باید باد", "می‌شود برود", "شدت", "ساختش", "نزدش", "بدنش", "چشمم", "دیدنش", "خریدهایش", "بارش", "بازگشتش", "برخوردش", "کشتی‌اش",
                                  "باید ساختمان", "می‌شود گفتمان", "نباید شکست", "باید درخواستت", "شاید بدرد", "وادارش", "فراگیرش", "برآوردش", "باختش",
                                  "بدردم", "بدیدم", "نفت‌ام", "وا‌کنش", "ننه‌اش", "ندارش", "بچشمان", "بارزش", "برویش"])
def test_no_whole_group(text):
    assert not groups(*map(A.analyze, text.split()))


@pytest.mark.parametrize("parts,rows", [
    ("modal verb", """باید برود رفتن 3|باید میرفت رفتن 3|باید بروم رفتن 1|باید بگویم گفتن 1|باید می‌رفتم رفتن 1|باید می‌گفتم گفتن 1|نباید بخورد خوردن 3
        |باید کرد کردن -|باید دید دیدن -|نباید برداشت برداشتن -|میتوان فریفت فریفتن -|میتوان رفت رفتن -|میتوان گفت گفتن -|نمی‌توان برد بردن -|بتوان گفت گفتن -
        |می‌شود رفت رفتن -|نمی‌شود کرد کردن -|میشد رفت رفتن -|بشود رفت رفتن -"""),
    ("modal verb perfect", "باید رفته باشد رفتن 3|باید رفته باشم رفتن 1|باید گفته باشم گفتن 1|باید کرده باشی کردن 2|باید خریده باشد خریدن 3"),
    ("modal verb passive", "نباید برداشته شود برداشتن 3"),
    ("modal verb passive perfect", """باید کشته شده باشد کشتن 3|نباید برداشته شده باشد برداشتن 3|نباید برگردانده شده باشد برگرداندن 3
        |نباید برافروخته شده باشد برافروختن 3"""),
    ("verb passive perfect", "کشته شده است کشتن 3|رانده شده است راندن 3|کنده شده است کندن 3"),
    ("verb future passive", "خورده خواهد شد خوردن 3|کشته خواهد شد کشتن 3"),
    ("progressive verb", "دارم می‌روم رفتن 1|داری میروی رفتن 2|دارند میروند رفتن 3|داشتیم میرفتیم رفتن 1|داشت می‌آمد آمدن 3"),
    ("verb object", "دیدمش دیدن 1"),
])
def test_groups_of_batenis_grammar(parts, rows):
    for *words, lemma, person in map(str.split, rows.split("|")):
        assert (lemma, person, parts) in {(c.lemma, str(c.person or "-"), " ".join(c.parts)) for c in groups(*map(A.analyze, words))}, words


def test_groups_keep_the_tenses():
    for text, parts in (("دیده شده بوده است", "verb passive perfect perfect"), ("رفته ام", "verb perfect")):
        c, = groups(*map(A.analyze, text.split()))
        assert (c,) == constructions(*map(A.analyze, text.split())) and c.parts == tuple(parts.split())
    assert [c.components for c in groups(A.analyze("رفتم"))] == [A.analyze("رفتم").readings]
    assert not groups(A.analyze("باید"), A.analyze("برود"), separator="، ")


PERSONS = [(p, n) for n in ("sing", "plur") for p in (1, 2, 3)]


@pytest.mark.parametrize("forms,lemma,polarity", [("هسم هسی هس هسیم هسین هسن", "بودن", "pos"), ("نیسم نیسی نیس نیسیم نیسین نیسن", "بودن", "neg")])
def test_the_spoken_copula(forms, lemma, polarity):
    for form, person in zip(forms.split(), PERSONS):
        r, = A.analyze(form).readings
        assert (r.lemma, r.mood, (r.person, r.number), r.polarity) == (lemma, "indicative", person, polarity) and "colloquial" in r.rules
    assert {(r.mood, r.person) for f in ("نیستین", "هستین") for r in A.analyze(f).readings if r.mood == "indicative"} == {("indicative", 2)}
    assert A.analyze("هستن").readings[0].mood == "indicative" and not A.analyze("هسند").readings


@pytest.mark.parametrize("form,lemma,aspect,person,number,polarity", [
    ("رفته‌م", "رفتن", "perfect", 1, "sing", "pos"), ("دیده‌یم", "دیدن", "perfect", 1, "plur", "pos"),
    ("گفته‌ین", "گفتن", "perfect", 2, "plur", "pos"), ("خورده‌ید", "خوردن", "perfect", 2, "plur", "pos"), ("نیومده‌ن", "آمدن", "perfect", 3, "plur", "neg"),
    ("برگشته‌م", "برگشتن", "perfect", 1, "sing", "pos"), ("می‌گفته‌ی", "گفتن", "imperfective_perfect", 2, "sing", "pos"),
    ("میرفته‌م", "رفتن", "imperfective_perfect", 1, "sing", "pos"), ("نمیدیده‌ن", "دیدن", "imperfective_perfect", 3, "plur", "neg"),
    ("میرفته‌ام", "رفتن", "imperfective_perfect", 1, "sing", "pos"),
])
def test_the_spoken_perfect(form, lemma, aspect, person, number, polarity):
    assert (lemma, aspect, person, number, polarity) in {(r.lemma, r.aspect, r.person, r.number, r.polarity) for r in A.analyze(form).readings}


def test_the_simple_past_is_not_also_the_perfect():
    assert {r.aspect for f in ("رفتم", "رفتین", "دیدن") for r in A.analyze(f).readings} == {"perfective"}


@pytest.mark.parametrize("token", ["رفته‌ی", "گفته‌ی", "شده‌ی", "نگفته‌ی", "برگشته‌ی", "خانه‌م", "باره", "بارن", "برفهای", "گندم", "بگندم", "ترکانی", "غلتانی", "چرانی",
                                   "داش", "داشی", "داشم", "رف", "نرفم", "نداشه", "خواهه", "آمدش", "نبودش", "مردش", "نشستش", "شستش", "آتش", "ارتش", "خدمتش", "کشتش", "خورش"])
def test_what_is_no_spoken_verb(token):
    assert not A.analyze(token).readings


@pytest.mark.parametrize("form,lemma,aspect", [("رفتش", "رفتن", "perfective"), ("اومدش", "آمدن", "perfective"), ("نیومدش", "آمدن", "perfective"),
                                               ("می‌رفتش", "رفتن", "imperfective"), ("نمیومدش", "آمدن", "imperfective")])
def test_sh_for_the_subject(form, lemma, aspect):
    r, = A.analyze(form).readings
    assert (r.lemma, r.tense, r.aspect, r.person, r.number) == (lemma, "past", aspect, 3, "sing") and "subject_sh" in r.rules
    assert [c.parts for c in groups(A.analyze(form))] == [("verb",)]


@pytest.mark.parametrize("text,polarity", [("کلیدت توی کیف هستش", "pos"), ("برادرم امروز اینجا نیستش", "neg")])
def test_sh_after_the_copula(text, polarity):
    *_, last = map(A.analyze, text.split())
    r, = last.readings
    assert (r.lemma, r.tense, r.mood, r.person, r.number, r.polarity) == ("بودن", "present", "indicative", 3, "sing", polarity)
    assert {"colloquial", "subject_sh"} <= set(r.rules)
    assert [(c.lemma, c.polarity, c.parts) for c in groups(last)] == [("بودن", polarity, ("verb",))]
    assert not groups(A.analyze("رفته"), last) and not groups(A.analyze("باید"), last)


@pytest.mark.parametrize("token", "دستش پشتش گفتش استش هستمش نیستمش هستشم".split())
def test_what_only_looks_like_the_copula_with_sh(token):
    assert not A.analyze(token).readings


def test_sh_on_a_verb_with_an_object_stays_the_object():
    assert not A.analyze("می‌بردش").readings and {c.parts for c in groups(A.analyze("می‌بردش"))} == {("verb", "object")}


def test_mi_did_is_seeing_then_giving():
    for form in ("می‌دید", "نمی‌دید", "میدید"):
        assert [(r.lemma, r.person, r.number) for r in A.analyze(form).readings] == [("دیدن", 3, "sing"), ("دادن", 2, "plur")]


@pytest.mark.parametrize("text,lemma,kind,person,number", [
    ("دیده باشه", "دیدن", "perfect_subjunctive", 3, "sing"), ("نرفته باشین", "رفتن", "perfect_subjunctive", 2, "plur"), ("گفته باشن", "گفتن", "perfect_subjunctive", 3, "plur"),
    ("خورده بودین", "خوردن", "past_perfect", 2, "plur"), ("خریده بودن", "خریدن", "past_perfect", 3, "plur"), ("گفته نبودن", "گفتن", "past_perfect", 3, "plur"),
    ("شنیده بوده‌م", "شنیدن", "remote_past_perfect", 1, "sing"), ("اومده بوده", "آمدن", "remote_past_perfect", 3, "sing"), ("دیده بوده‌ی", "دیدن", "remote_past_perfect", 2, "sing"),
    ("خواهین رفت", "رفتن", "future", 2, "plur"), ("نخواهن گفت", "گفتن", "future", 3, "plur"), ("دیده شده‌م", "دیدن", "passive", 1, "sing"),
    ("داشم می‌رفتم", "رفتن", "progressive", 1, "sing"), ("داش می‌گفت", "گفتن", "progressive", 3, "sing"), ("داشن می‌اومدن", "آمدن", "progressive", 3, "plur"),
    ("داشتش میومد", "آمدن", "progressive", 3, "sing"), ("داشت میرف", "رفتن", "progressive", 3, "sing"),
])
def test_spoken_tenses_of_two_words(text, lemma, kind, person, number):
    assert (lemma, kind, person, number) in {(c.lemma, c.construction, c.person, c.number) for c in constructions(*map(A.analyze, text.split()))}


@pytest.mark.parametrize("text", ["بسته بودن", "وابسته نبودن", "داشم می‌رفتی", "خانه باشه"])
def test_what_is_no_spoken_tense(text):
    assert not constructions(*map(A.analyze, text.split()))


def test_a_spoken_perfect_after_bayad():
    assert {c.parts for c in groups(*map(A.analyze, "باید رفته باشه".split()))} == {("modal", "verb", "perfect")}


@pytest.mark.parametrize("form", "می‌گندد گندید گندیده می‌گنده بگندد".split())
def test_gandidan(form):
    assert lemmas(form) == {"گندیدن"} and lemmas("بگند") == {"گفتن"}
