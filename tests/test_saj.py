import pytest

from ghazal_nlp import figures, saj

SEEN = [
    ("سجع متوازی", "توانگری به هنر است نه به مال و بزرگی به عقل نه به سال.", "مال سال"),
    ("سجع متوازی", "باران رحمت بی‌حسابش همه را رسیده و خوان نعمت بی‌دریغش همه جا کشیده.", "رسیده کشیده"),
    ("سجع متوازی", "قاضی را در آن مدت نفس طالب بود و شهوت غالب.", "طالب غالب"),
    ("سجع مطرف", "یکی تحرمهٔ عشا بسته و یکی منتظر عشا نشسته.", "بسته نشسته"),
    ("سجع مطرف", "تا مصیبت دو نشود؛ یکی نقصان مایه و دیگر شماتت همسایه.", "مایه همسایه"),
    ("سجع مطرف", "از دست متوقعان به جان آمده‌اند و از رقعهٔ گدایان به فغان.", "جان فغان"),
    ("سجع متوازن", "الهی ای دانندهٔ هر چیز و سازندهٔ هر کار، ای شنوندهٔ هر آواز و پوشندهٔ هر راز.", "چیز کار"),
    ("ترصیع", "شیطان با مخلصان برنمی‌آید و سلطان با مفلسان.", "شیطان مخلصان سلطان مفلسان"),
    ("ترصیع", "شربتی است چشیدنی و ضربتی است کشیدنی.", "شربتی چشیدنی ضربتی کشیدنی"),
    ("موازنه", "اندک اندک خیلی شود و قطره قطره سیلی گردد.", "اندک اندک خیلی قطره قطره سیلی"),
]


@pytest.mark.parametrize("figure, text, words", SEEN)
def test_a_pair_is_named_with_its_kind(figure, text, words):
    assert (figure, tuple(words.split())) in [(f.figure, f.words) for f in saj.find(text)]


def test_a_shared_measure_alone_needs_another_pair_beside_it():
    assert saj.find("الهی ای دانندهٔ هر چیز و سازندهٔ هر کار، بر ما ببخش.") == []


def test_a_find_says_where_its_words_stand():
    text = "در آن سال باران نیامد.\nفریب دشمن مخور و غرور مداح مخر، که این دام زرق نهاده است و آن دامن طمع گشاده."
    for f in saj.find(text):
        assert [text.splitlines()[line][a:b] for line, a, b in f.at] == list(f.words)
    assert ("نهاده", "گشاده") in [f.words for f in saj.find(text)]


PLAIN = [
    "",
    "سلام",
    "پارسال سه ماه در اصفهان ماندم و هر روز از روی همان پل رد شدم.",
    "قطار ساعت هفت حرکت می‌کند و نزدیک ظهر به مشهد می‌رسد.",
    "کتاب را روی میز گذاشت، پنجره را بست و چراغ را خاموش کرد.",
    "ظرف‌ها را شستم و لباس‌ها را پهن کردم.",
    "بچه‌ها در حیاط بازی می‌کردند و مادرشان از پنجره نگاهشان می‌کرد.",
    "تاریخ انتشار: ۱۳۹۶/۰۳/۲۷ آخرین اخبار",
]


@pytest.mark.parametrize("text", PLAIN)
def test_plain_prose_has_none(text):
    assert saj.find(text) == []


def test_one_chance_rhyme_in_a_long_text_is_left_out():
    pair, rest = "قاضی را در آن مدت نفس طالب بود و شهوت غالب.", "قطار ساعت هفت حرکت می‌کند و نزدیک ظهر به مشهد می‌رسد. "
    assert saj.find(pair) and not saj.find(rest * 12 + pair)


def test_a_verse_with_inner_rhyme_names_its_kind():
    found = figures.find("تو کمان کشیده و در کمین که زنی به تیرم و من غمین\nهمهٔ غمم بود از همین که خدا نکرده خطا کنی".splitlines())
    assert [f.words for f in found if f.figure == "سجع متوازی"] == [("کمین", "غمین"), ("غمین", "همین")]
