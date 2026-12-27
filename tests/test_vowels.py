import unicodedata
from collections import Counter

import pytest

from ghazal_nlp import vowels
from ghazal_nlp.vowels import (
    DAMMA, DAMMATAN, FATHA, FATHATAN, HAMZA, KASRA, SHADDA, SUKUN, TATWEEL, ZWNJ, Lexicon, build_lexicon,
    canonicalize, either, full, house, measure, readings_of, refusal_census, review_queue, skeleton, split_terminal,
)

KARM, KARAM = "ک" + FATHA + "ر" + SUKUN + "م", "ک" + FATHA + "ر" + FATHA + "م"


def readings(*forms):
    return tuple(r.form for r in readings_of(Counter(forms)))


@pytest.fixture
def small():
    return build_lexicon(Counter({
        "گ" + KASRA + "ل": 6, "گ" + DAMMA + "ل": 4, "گل": 100, "خ" + FATHA + "انه": 3, "خانه": 50,
        "سر" + KASRA: 9, "سر": 40, "درخت": 20,
    }))


def test_nfd_would_turn_persian_heh_into_kurdish_ae():
    assert unicodedata.normalize("NFD", "ۀ") == "ە" + HAMZA
    assert unicodedata.normalize("NFC", "ە" + HAMZA) != "ه" + HAMZA
    assert unicodedata.normalize("NFC", "ه" + HAMZA) == "ه" + HAMZA
    assert canonicalize("خانۀ") == canonicalize("خانه" + HAMZA) == "خانه" + HAMZA
    assert canonicalize("دیدە" + HAMZA) == "دیده" + HAMZA


def test_canonicalisation():
    assert canonicalize("ش" + DAMMA + DAMMA + "کر") == "ش" + DAMMA + "کر"
    assert canonicalize("شک" + SHADDA + FATHA + "ر") == canonicalize("شک" + FATHA + SHADDA + "ر") == "شک" + FATHA + SHADDA + "ر"
    assert canonicalize("فِي") == "فِی" and canonicalize("كتاب") == "کتاب"
    assert canonicalize("کـتاب") == "کتاب" and canonicalize(TATWEEL) == TATWEEL
    assert canonicalize("دل" + ZWNJ + KASRA) == "دل" + KASRA
    assert canonicalize("ام" + ZWNJ + DAMMA + SHADDA + "الخبائث") == "ام" + DAMMA + SHADDA + ZWNJ + "الخبائث"
    assert canonicalize(KASRA + "سر") == "سر" and canonicalize("کتاب" + ZWNJ) == "کتاب"
    assert canonicalize("مسا" + HAMZA + "له") == "مسأله"
    assert canonicalize(KASRA) == KASRA and canonicalize(ZWNJ) == ZWNJ
    assert canonicalize("شا" + ZWNJ + HAMZA + "ن" + KASRA) == "شأ" + ZWNJ + "ن" + KASRA
    assert canonicalize("بِیْن") == "بِیْن" and canonicalize("بَیْن") == "بَیْن" and canonicalize("بُود") == "بُود"


@pytest.mark.parametrize("token", [
    "شُُکر", "شک" + SHADDA + FATHA + "ر", "دل" + ZWNJ + KASRA, "خانۀ", "فِي", "کـتاب", KASRA + "سر",
    "ام" + ZWNJ + DAMMA + SHADDA + "الخبائث", TATWEEL, "شا" + ZWNJ + HAMZA + "ن" + KASRA,
])
def test_canonicalise_is_idempotent(token):
    assert canonicalize(canonicalize(token)) == canonicalize(token)


def test_what_canonicalisation_refuses():
    assert SHADDA in canonicalize("ش" + SHADDA + "کر")
    assert len(readings(KARM, KARAM)) == 2 and len(readings(KARM.replace(SUKUN, ""), KARAM)) == 1
    for left, right in [("رحمة", "رحمه"), ("مسأله", "مساله"), ("آرد", "ارد"), ("می" + ZWNJ + "رود", "میرود")]:
        assert skeleton(canonicalize(left)) != skeleton(canonicalize(right))


def test_only_different_vowels_on_one_letter_make_two_readings():
    shukr = "ش" + DAMMA + "ک" + SUKUN + "ر"
    assert readings("ش" + DAMMA + "کر", shukr) == (shukr,)
    assert len(readings("شک" + SHADDA + "ر", "شک" + FATHA + "ر")) == 1
    assert len(readings("ش" + DAMMA + "کر", "ش" + KASRA + "کر")) == 2
    assert len(readings("ش" + FATHA + "ک" + FATHA + SHADDA + "ر", "ش" + KASRA + "ک" + FATHA + SHADDA + "ر")) == 2
    assert len(readings("و" + FATHA, "و" + DAMMA)) == 2


def test_a_vowel_letter_with_a_sukun_is_long_or_a_diphthong():
    assert either("وَزِیْر") == ("وَزِیر", "وَزَیْر") and either("نُوْ") == ("نُو", "نَو") and split_terminal("نُوْ") == ("نُوْ", "")
    assert readings("وَزِیْر") == ("وَزِیر",) and readings("مَلْزُوْم", "مَلْزُوم") == ("مَلْزُوم",) and readings("فِیْ") == ("فِی",)
    assert readings("خُمِیْن", "خُمَیْن") == ("خُمَیْن",) and readings("دَوْر") == ("دَوْر",)
    assert readings_of({"دِیْن": 2, "دِین": 3, "دَیْن": 1}, {"دِیْن": {"a": 2}, "دِین": {"a": 1, "b": 2}, "دَیْن": {"b": 1}})[0] == vowels.Reading(
        "دِین", 5, 1, {"a": 3, "b": 2})


@pytest.mark.parametrize("form, wrong", [
    ("وَزیر", "وَزَیْر"), ("عَظیم", "عَظَیْم"), ("حَبیب", "حَبَیْب"), ("عُیُون", "عُیَوْن"), ("الطَّریق", "الطَّرَیْق"), ("یُونُس", "یَوْنُس"),
    ("خُمَیْن", "خُمِین"), ("بَیْنَکُم", "بِینَکُم"), ("هَوْهانِس", "هُوهانس"), ("رَیْموند", "رِیْموند")])
def test_long_vowels_and_diphthongs_of_the_table(form, wrong):
    forms = {r.form for r in vowels.lookup(form)}
    assert form in forms and wrong not in forms


@pytest.mark.parametrize("text, form", [("وَزِیْر آمد", "وَزیر"), ("نُوْروز آمد", "نَوروز"), ("نَوْروز آمد", "نَوروز")])
def test_a_written_sukun_allows_both(text, form):
    assert vowels.choose(text)[0].form == form


def test_a_partial_form_joins_the_reading_that_carries_its_marks():
    sugar = "ش" + KASRA + "ک" + FATHA + SHADDA + "ر"
    result = readings_of(Counter({"شک" + SHADDA + "ر": 373, "ش" + DAMMA + "ک" + SUKUN + "ر": 5, sugar: 26}))
    assert next(r for r in result if r.form == sugar).count == 399
    forms = {"ش" + DAMMA + "کر": 3, "شک" + SUKUN + "ر": 1}
    assert all(r.form in forms for r in readings_of(Counter(forms)))


@pytest.mark.parametrize("forms, shown", [
    ({"بُود": 90, "بُوَد": 9}, ["بُود", "بُوَد"]),
    ({"سَال": 90, "سَاَل": 2}, ["سَال", "سَاَل"]),
    ({"پِیش": 90, "پِیَش": 9}, ["پِیش", "پِیَش"]),
    ({"حَالَا": 90, "حالاً": 9}, ["حَالَا", "حالاً"]),
    ({"کَارْهَا": 1, "کارهاً": 4}, ["کَارْهَا", "کارهاً"]),
    ({"کَامْلَا": 4, "کاملاً": 90}, ["کاملاً", "کَامْلَا"]),
    ({"بُود": 90, "بوُد": 9, "بود": 1}, ["بُود"]),
    ({"بِیا": 9, "بِیَا": 90}, ["بِیَا"]),
    ({"خَواهَر": 90, "خواهَر": 1}, ["خَواهَر"]),
    ({"تَقْوِیَت": 90, "تقویَت": 1}, ["تَقْوِیَت"]),
])
def test_a_pronounced_form_keeps_its_long_vowels(forms, shown):
    assert [r.form for r in readings_of(forms, complete={next(iter(forms))})] == shown


def test_a_stray_mark_on_a_long_vowel_is_not_shown():
    assert readings("قَالُوا", "قَالُوا", "قَالُوَا") == ("قَالُوا",)
    assert readings("فَاِنَّه", "فَاِنَّه", "فانَّه") == ("فَاِنَّه",)
    assert readings("بُود", "بُوَد") == ("بُوَد",)
    assert canonicalize("آَدَم") == "آدَم"


@pytest.mark.parametrize("forms, base, shown", [
    ({"قبلاً": 900, "قُبُلًا": 3, "قُبُلاً": 3, "قَبلاً": 4}, {"قَبْل": 99, "قُبُل": 1}, ["قَبْلاً", "قُبُلًا"]),
    ({"بعداً": 9000, "بُعْداً": 25, "بَعداً": 2}, {"بَعْد": 80, "بُعْد": 20}, ["بَعْداً", "بُعْداً"]),
    ({"فعلاً": 900, "فَعَلا": 1, "فِعْلا": 1}, {"فِعْل": 9, "فَعَل": 8}, ["فِعْلاً", "فَعَلا"]),
    ({"قطعاً": 900, "قِطَعاً": 3}, {"قَطْع": 9, "قِطَع": 1}, ["قَطْعاً", "قِطَعاً"]),
    ({"مسلماً": 900, "مُسْلِماً": 9, "مسلّماً": 9}, {"مُسَلَّم": 6, "مُسْلِم": 5}, ["مُسَلَّماً", "مُسْلِماً"]),
    ({"مرتباً": 900, "مَرْتَبَاً": 1}, {"مُرَتَّب": 9}, ["مُرَتَّباً", "مَرْتَبَاً"]),
    ({"مثلاً": 9000, "مَثَلاً": 50}, {"مِثْل": 80, "مَثَل": 20}, ["مَثَلاً"]),
    ({"مجازاً": 50, "مَجازاً": 5}, {"مُجَاز": 9, "مَجَاز": 5}, ["مَجازاً"]),
    ({"دقیقاً": 900}, {"دَقِیق": 9}, ["دقیقاً"]),
    ({"غالباً": 900, "غَالِبا": 2}, {"غَالِب": 9}, ["غَالِباً"]),
    ({"سعداً": 6, "سُعَدا": 2}, {"سَعْد": 9}, ["سُعَدا"]),
    ({"قاماً": 2, "قَامَا": 1}, {"قَام": 4}, ["قَامَا"]),
    ({"ابتداً": 19, "ابْتَدا": 1}, {}, ["ابْتَدا"]),
    ({"پرولتاریاً": 9, "پُرُولِتاریا": 1}, {"پُرُولِتاری": 9}, ["پُرُولِتاریا"]),
])
def test_a_bare_tanvin_has_the_vowels_of_its_base_word(forms, base, shown):
    result = readings_of(forms, base=readings_of(base))
    assert [r.form for r in result] == shown and sum(r.count for r in result) == sum(forms.values())


@pytest.mark.parametrize("form", ["قَبلاً", "بَعداً", "فِعلاً", "قَطعاً", "مُسَلَّماً", "مُرَتَّباً"])
@pytest.mark.parametrize("sentence", ["{} آمده بود.", "او {} این کار را انجام داده است.", "این موضوع {} روشن نیست."])
def test_choose_and_mark_follow_the_table_for_adverbs(form, sentence):
    for word in (skeleton(form), skeleton(form) + FATHATAN):
        text = sentence.format(word)
        assert next(c.form for c in vowels.choose(text) if c.word == word) == form
        marked = vowels.mark(text, mode="full")
        assert "قُبُل" not in marked and marked.count(FATHATAN) <= 1


@pytest.mark.parametrize("form, spelt", [
    ("سَال", "سال"), ("پِیش", "پیش"), ("کَارْهَا", "کارْها"), ("اِیرَان", "ایران"), ("سَوَار", "سَوار"), ("دِیَار", "دِیار"),
    ("مَوْج", "مَوْج"), ("کَیْ", "کَیْ"), ("دِیَه", "دِیَه"), ("دُوَل", "دُوَل"), ("نِوِیس", "نِوِیس"), ("جُوَان", "جُوَان"), ("خَوَاصّ", "خَوَاصّ"), ("خْوَاهَر", "خْواهَر"), ("شِیوَا", "شیوَا"), ("مُوسَی", "مُوسَی"),
    ("وَالسَّلَام", "وَالسَّلام"), ("وَالِد", "والِد"), ("اَبُوالْفَضْل", "اَبُوالْفَضْل"), ("بُود", "بُود")])
def test_a_long_vowel_needs_no_mark_before_it(form, spelt):
    assert house(form) == spelt == house(spelt)


def test_the_mark_of_a_long_vowel_is_implied():
    assert house("بُود", ()) == "بود" and house("دُو", {1}) == "دُو" and house("خُوشْبُو", {1}) == "خُوشْبو"
    assert [full(f) for f in ("بود", "سال", "قالوا", "سَوار", "خَواهَر", "مَوْج", "ایران", "دِیَه")] == ["بُود", "سَال", "قَالُوا", "سَوَار", "خَواهَر", "مَوْج", "اِیرَان", "دِیَه"]
    assert vowels.housed((vowels.Reading("سَال", 3, 1, {"a": 3}), vowels.Reading("سُل", 2, 1, {"a": 2}), vowels.Reading("سال", 1, 1, {"a": 1}))) == (
        vowels.Reading("سال", 4, 2, {"a": 4}), vowels.Reading("سُل", 2, 1, {"a": 2}))


def test_final_letter_marks_are_syntax():
    assert split_terminal(canonicalize("سر" + KASRA)) == ("سر", KASRA)
    assert split_terminal(canonicalize("خانۀ")) == ("خانه", HAMZA)
    assert split_terminal(canonicalize("حق" + SHADDA + KASRA)) == ("حق" + SHADDA, KASRA)
    assert split_terminal("و" + FATHA) == ("و" + FATHA, "")
    assert split_terminal(canonicalize("اصلا" + FATHATAN)) == ("اصلا" + FATHATAN, "")
    assert split_terminal(canonicalize("س" + KASRA + "ر" + SHADDA + DAMMATAN)) == ("س" + KASRA + "ر" + SHADDA, DAMMATAN)
    assert [vowels.TERMINAL[m] for m in KASRA + HAMZA + DAMMATAN + SUKUN] == ["ezafe", "ezafe_he", "i3rab", "pausal"]


def test_the_lexicon(small):
    assert "درخت" not in small and small.lookup("درخت") is None
    assert "سر" not in small
    assert small["خانه"].settled and not small["گل"].settled
    assert [e.skeleton for e in small.ambiguous()] == ["گل"] and small["گل"].total == 110
    assert small["گل"].ambiguous(min_evidence=4) and not small["گل"].ambiguous(min_evidence=5)
    assert small.lookup("گل" + KASRA) is small.lookup("گ" + DAMMA + "ل") is small["گل"]


def test_measure_and_queue(small):
    m = measure(Counter({"گل": 10, "خانه": 5, "درخت": 5}), small)
    assert (m["tokens"], m["ambiguous"], m["settled"], m["unattested"], m["ambiguous_share"]) == (20, 10, 5, 5, 0.5)
    assert [(k, reason) for k, reason, _, _ in review_queue(small)] == [("گل", "rare_reading")]
    counts = Counter({KARM: 3, KARAM: 3})
    census = refusal_census(counts, build_lexicon(counts))
    assert census["sukun_deletion_would_merge_skeletons"] == 1
    assert set(census) >= {f"{name}_would_merge_skeletons" for name in vowels.REFUSED_FOLDS}


def test_the_lexicon_round_trips(small, tmp_path):
    vowels.write(small, review_queue(small), {}, tmp_path)
    assert Lexicon.load(tmp_path / "vowels-lexicon.tsv") == small


def test_the_shipped_lexicon():
    lex = vowels.lexicon()
    assert any(e.ambiguous() and e.ezafe > 0 for e in lex.values())
    assert all(r.sources and r.count == sum(r.sources.values()) and skeleton(r.form) == e.skeleton
               for e in lex.values() for r in e.readings)
    assert [vowels.lookup(w)[0].form for w in ("بود", "سال", "پیش", "کتاب", "دست", "خواهر", "قالوا", "سید", "کارها",
                                                     "قبلا", "بعدا", "فعلا", "قطعا", "مسلما", "مرتبا", "صرفا", "مثلا")] == [
        "بود", "سال", "پیش", "کِتاب", "دَسْت", "خَواهَر", "قالوا", "سِیِّد", "کارْها",
        "قَبْلاً", "بَعْداً", "فِعْلاً", "قَطْعاً", "مُسَلَّماً", "مُرَتَّباً", "صِرْفاً", "مَثَلًا"]
    assert not any("آ" + m in r.form for e in lex.values() for r in e.readings for m in vowels.HARAKAT)
    assert "# source: Ganjoor" in (vowels.DATA / "vowels-lexicon.tsv").read_text(encoding="utf-8")


@pytest.mark.parametrize("form, source", [
    ("قابِلِه", "najafi-1387"), ("نَوْبَرانِه", "najafi-1387"), ("سَرْطَویلِه", "najafi-1387"), ("شِلَخْتِه", "najafi-1387"),
    ("آپارْتْمان", "najafi-1387-spoken"), ("تِلْفُن", "najafi-1387-spoken"), ("کَلْمِه", "najafi-1387-spoken")])
def test_spoken_words_have_the_dictionarys_reading(form, source):
    assert any(r.form == form and source in r.sources for r in vowels.lookup(form))


@pytest.mark.parametrize("form", ["کَلَمِه", "تِلِفُن", "آپارْتِمان", "مِعْدِه", "شُدِه", "کُرِه"])
def test_a_spoken_reading_does_not_come_first(form):
    assert vowels.lookup(form)[0].form == form


@pytest.mark.parametrize("marked", ["این کَلَمِه را نِوِشتَم.", "تِلِفُن زَنگ زَد.", "کُرِه جُنوبی بَرَندِه شُد.", "او شَلَختِه اَست."])
def test_a_sentence_keeps_the_common_reading(marked):
    assert vowels.mark(skeleton(marked), mode="full") == marked
