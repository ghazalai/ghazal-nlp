import pytest

from ghazal_nlp import rhyme
from ghazal_nlp.rhyme_eval import comparable

HAFEZ = """دلم جز مهر مه‌رویان طریقی بر نمی‌گیرد
ز هر در می‌دهم پندش ولیکن در نمی‌گیرد
خدا را ای نصیحتگو حدیث ساغر و می گو
که نقشی در خیال ما از این خوشتر نمی‌گیرد""".split("\n")


def test_a_ghazal_with_a_radif():
    r, = rhyme.scan(HAFEZ, "ghazal")
    assert (r.qafiya, r.radif, r.words, r.letters) == ("ر", "نمی‌گیرد", ("بر", "در", "خوشتر"), "رنمیگیرد")
    assert r.lines == (0, 1, 3) and not r.off and not r.abstention


def test_each_masnavi_couplet_rhymes_on_its_own():
    first, second = rhyme.scan(["بشنو این نی چون شکایت می‌کند", "از جدایی‌ها حکایت می‌کند",
                                "کز نیستان تا مرا ببریده‌اند", "در نفیرم مرد و زن نالیده‌اند"], "masnavi")
    assert (first.qafiya, first.radif) == ("کایت", "می‌کند")
    assert (second.qafiya, second.radif, second.words) == ("یدهاند", "", ("ببریده‌اند", "نالیده‌اند"))


def test_a_robai_rhymes_on_lines_one_two_and_four():
    r, = rhyme.scan(["ای کاش که جای آرمیدن بودی", "یا این ره دور را رسیدن بودی",
                     "کاش از پی صد هزار سال از دل خاک", "چون سبزه امید بردمیدن بودی"], "robai")
    assert (r.qafiya, r.radif, r.lines, r.off) == ("یدن", "بودی", (0, 1, 3), ())


def test_an_opening_line_that_misses_the_rhyme_is_reported():
    r, = rhyme.scan(["سر آن ندارد امشب که برآید آفتابی", "که چه فکرها برآید ز درون خوابی",
                     "تو مگر نه در جهانی که دمی بگیری آرام", "به حجاب اگر نماند برهد ز اضطرابی"], "ghazal")
    assert r.qafiya.endswith("ابی") and r.off == ()
    r, = rhyme.scan(["اول سخن این است", "که چه فکرها برآید ز درون خوابی",
                     "تو مگر نه در جهانی که دمی بگیری آرام", "به حجاب اگر نماند برهد ز اضطرابی"], "ghazal")
    assert r.off == (0,)


def test_the_same_rhyme_word_twice_is_a_fact():
    r, = rhyme.scan(["ما را ز خیال تو چه پروای شراب است", "خم گو سر خود گیر که خمخانه خراب است",
                     "گر خمر بهشت است بریزید که بی دوست", "هر شربت عذبم که دهی عین عذاب است",
                     "افسوس که ایام جوانی همه بگذشت", "این خانه دگر بار ز سیلاب خراب است"], "ghazal")
    assert r.repeated == ("خراب",) and r.radif == "است"


def test_a_repeated_rhyme_word_says_where_and_how_many_couplets_later():
    r, = rhyme.scan(["ابر آذاری برآمد از کران کوهسار", "باد فروردین بجنبید از میان مرغزار",
                     "این یکی گل برد سوی کوهسار از مرغزار", "وان گلاب آورد سوی مرغزار از کوهسار"], "qasida")
    assert r.again == (rhyme.Repeat("کوهسار", (0, 3), 1),) and r.repeated == ("کوهسار",)


def test_first_hemistichs_that_rhyme_too():
    r, = rhyme.scan(["صبر کن ای دل که صبر سیرت اهل صفاست", "چارهٔ عشق احتمال شرط محبت وفاست",
                     "مالک رد و قبول هر چه کند پادشاست", "گر بزند حاکم است ور بنوازد رواست",
                     "گر چه بخواند هنوز دست جزع بر دعاست", "ور چه براند هنوز روی امید از قفاست"], "ghazal")
    assert r.inner == (2, 4)
    r, = rhyme.scan(["بر آنم گر تو باز آیی که در پایت کنم جانی", "و زین کم‌تر نشاید کرد در پای تو قربانی",
                     "امید از بخت می‌دارم بقای عمر چندانی", "کز ابر لطف باز آید به خاک تشنه بارانی",
                     "مگر لیلی نمی‌داند که بی‌دیدار میمونش", "فراخای جهان تنگ است بر مجنون چو زندانی؟"], "ghazal")
    assert r.inner == (2,)
    assert rhyme.scan(HAFEZ, "ghazal")[0].inner == ()


def test_the_pieces_of_a_mostazad_rhyme_as_its_lines_do():
    main, pieces = rhyme.scan(["این مغبچگان به ما ملامت چه کنند", "بی جرم و خطا", "ما را به در از کوی سلامت چه کنند", "از راه جفا",
                               "امروز اگر کشند ما را بستم", "وز پیش برند", "فردا که بود روز قیامت چه کنند", "ماییم و شما"], "mostazad")
    assert (main.qafiya, main.radif, main.lines) == ("امت", "چه کنند", (0, 2, 6))
    assert (pieces.qafiya, pieces.lines, pieces.off) == ("ا", (1, 3, 7), ())
    main, pieces = rhyme.scan(["تا هجر تو با منش وصالی باشد", "گر دست رها کند خیالی باشد", "از دامن من",
                               "از ساعد سیمین کمری ساز مرا", "ور زانک ترا ازین وبالی باشد", "در گردن من"], "mostazad")
    assert (main.qafiya, main.radif, main.lines) == ("الی", "باشد", (0, 1, 4))
    assert (pieces.qafiya, pieces.radif, pieces.lines) == ("ن", "من", (2, 5))


@pytest.mark.parametrize("lines,form,reason", [
    (HAFEZ, "tarji", "form_unknown"),
    (["یک سطر"], "ghazal", "too_few_lines"),
    (["امروز هوا خوب است", "فردا به مدرسه می‌روم", "این جمله قافیه ندارد", "آن یکی هم ندارد"], "ghazal", "no_shared_rhyme"),
])
def test_abstains(lines, form, reason):
    assert rhyme.scan(lines, form)[0].abstention == reason


def test_letters_ignore_how_they_are_encoded():
    assert rhyme.key("خانهٔ") == rhyme.key("خانه‌ی") == "خانهی"
    assert rhyme.key("مَرا،") == "مرا" and rhyme.key("آئین") == "ایین" and rhyme.key("ﮔﻞ") == "گل"
    assert comparable("یدهیاوست") == comparable("یدهاوست")
