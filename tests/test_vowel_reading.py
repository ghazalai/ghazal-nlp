"""One spelling and one sound for a reading, whatever its source's marking."""
import json

import pytest

from ghazal_nlp import vowels
from ghazal_nlp.vowel_reading import conventions, read, same, shared

ROWS = [line.split("\t") for line in (vowels.DATA / "vowels-lexicon.tsv").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("form,source,house,sound", [
    ("پوُرْمَک", "najafi-1387", "پورْمَک", "purmak"),
    ("سُوزْمانی", "najafi-1387", "سوزْمانی", "suzmâni"),
    ("قِیْقَناق", "najafi-1387", "قَیْقَناق", "qeyqanâq"),
    ("مِیدان", "steingass", "میدان", "midân"),
    ("مَوج", "dehkhoda", "مَوْج", "moj"),
    ("کِتَابْ", "homorich-train", "کِتاب", "ketâb"),
    ("خانَه", "dehkhoda", "خانَه", "xâne"),
    ("خانه", "najafi-1387", "خانِه", "xâne"),
    ("خَوَاهَر", "steingass", "خواهَر", "xâhar"),
    ("مُحَمَّد", "dehkhoda", "مُحَمَّد", "mohammad"),
])
def test_a_source_s_marks_become_the_house_s(form, source, house, sound):
    got = read(form, source)
    assert (got.form, got.sound, got.flags) == (house, sound, ())


def test_what_is_open_is_flagged_and_stays_as_written():
    assert read("واوِیلا").form == "واوِیلا" and read("واوِیلا").flags
    assert read("وَزِیْر", "fawiki").form == "وَزِیْر"
    assert read("گرگ", "fawiki").sound == "g?r?g"
    usual = read("مِیدان", "dehkhoda")
    assert (usual.form, usual.sound, usual.sure, usual.flags) == ("مِیدان", "meydân", "mیdân", ((1, "usual"),))


@pytest.mark.parametrize("form,said,house,sound", [
    ("واوِیلا", "vāveylā", "واوَیْلا", "vâveylâ"),
    ("مِیدان", "maydān", "مَیْدان", "meydân"),
    ("نوروز", "nowruz", "نَوْروز", "noruz"),
    ("خانه", "/xɒːˈne/", "خانِه", "xâne"),
])
def test_a_transcription_settles_what_the_marks_leave_open(form, said, house, sound):
    got = read(form, said=said)
    assert (got.form, got.sound, got.latin) == (house, sound, True)


def test_a_transcription_against_the_marks_is_reported():
    got = read("گُل", "dehkhoda", "gel")
    assert got.sound == "gol" and got.flags == ((0, "latin ge"),)
    assert read("گُل", "dehkhoda", "sang").flags == ((2, "latin"),)


def test_same_reading_or_not_or_open():
    din, deyn = read("دین", said="din"), read("دین", said="deyn")
    assert same(read("خانَه", "dehkhoda"), read("خانه", said="xāna")) is True
    assert same(din, deyn) is False
    assert same(read("دِین", "fawiki"), din) is None
    assert same(read("گرگ", "fawiki"), read("گُرْگ", "steingass")) is None


@pytest.mark.parametrize("word,one,other,verdict", [
    ("آلودگی", "āludagi", "āludegi", True),
    ("گرسنگی", "gorosnagi", "gorosnegi", True),
    ("خانگی", "xānagi", "xānegi", True),
    ("همبستگی", "hambastagi", "hambastegi", True),
    ("بارگی", "bāragi", "bāregi", True),
    ("بیرگی", "biragi", "biregi", False),
    ("سیاهرگی", "siyāhragi", "siyāhregi", False),
    ("سگی", "sagi", "segi", False),
    ("سنگی", "sangi", "sengi", False),
    ("بندگان", "bandagān", "bandegān", False),
    ("رادیو", "rādyo", "rādiyo", True),
    ("هدیه", "hadye", "hadiye", True),
    ("ایالت", "iyālat", "yālat", False),
    ("عیال", "ayāl", "iyāl", False),
    ("سیاه", "siyāh", "seyāh", False),
])
def test_two_ways_of_saying_one_reading(word, one, other, verdict):
    assert same(read(word, said=one), read(word, said=other)) is verdict


def test_the_a_before_gi_is_levelled_in_marks_too():
    assert read("آلودَگی", "dehkhoda").sound == read("آلودِگی", "dehkhoda").sound == "âludegi"
    assert read("آلودَگی", "dehkhoda").form == "آلودَگی"
    assert read("بی‌رَگی", "dehkhoda").sound == "biragi"


def test_a_doubled_last_yeh_after_fatha_is_ey():
    assert read("حَیّ", "dehkhoda").sound == read("حَیّ", said="hayy").sound == "hey"
    assert read("وَصیّ", "dehkhoda").sound == "vasi"


def test_a_transcription_puts_no_sukun_on_a_long_a():
    assert read("آلودگی", said="āludagi").form == "آلودَگی"


def test_a_shared_row_says_only_what_its_sources_agree_on():
    rows = conventions()
    assert shared([rows["dehkhoda"], rows["fawiki"]])["consonant"] == "open"
    assert shared([rows["dehkhoda"], rows["steingass"]])["kasra_yeh"] == "i"


def test_every_public_source_has_a_convention():
    assert json.loads((vowels.DATA / "vowels-sources.json").read_text(encoding="utf-8"))["sources"].keys() <= conventions().keys()


def test_the_table_changes_only_where_a_long_vowel_or_a_diphthong_is_marked_otherwise():
    for word, form, *_, sources in (row for row in ROWS[::50]):
        got = read(form, shared([conventions()[s] for s in json.loads(sources)]))
        assert vowels.skeleton(got.form) == vowels.skeleton(form)
        assert got.form == form or any(ch in form for ch in "اوی" + vowels.HEH)
