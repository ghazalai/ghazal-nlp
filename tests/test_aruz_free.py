from collections import Counter

from ghazal_nlp import aruz
from ghazal_nlp.aruz_free import BAHRS, reader

POEM = """باد می‌آید ز کوه
کوچه خاموش است
ماه می‌تابد به بام خانه‌ها
خانه‌ها در خواب سنگین مانده‌اند
هیچ کس بیدار نیست
جز من و باد"""


def test_every_cut_has_its_feet():
    r = reader()
    assert set(r.cuts) == set(BAHRS) == set(r.common)
    for cuts in r.cuts.values():
        for pattern, (feet, short) in cuts.items():
            assert "".join(aruz.FEET[foot] for foot in feet.split()) == pattern and pattern.endswith("-")
    assert r.cuts["رمل"]["-"] == ("فع", False) and r.cuts["رمل"]["-u---u-"] == ("فاعلاتن فاعلن", False)
    assert r.cuts["مضارع"]["--u-u-"] == ("مفعول فاعلن", False) and r.cuts["متقارب"]["u--u-"] == ("فعولن فعل", False)


def test_a_poem_is_read_whole():
    p = reader().read(POEM)
    assert (p.bahr, p.standard, p.reason) == ("رمل", "فاعلاتن فاعلاتن فاعلن", None) and p.confidence > 0.95
    assert [line.cuts[0].feet for line in p.lines] == [
        "فاعلاتن فاعلن", "فاعلاتن فع", "فاعلاتن فاعلاتن فاعلن", "فاعلاتن فاعلاتن فاعلن", "فاعلاتن فاعلن", "فاعلاتن"]


def test_a_poem_that_repeats_mafail():
    p = reader().read("""بمیرید بمیرید
در این عشق بمیرید
در این عشق چو مردید همه روح پذیرید
کز این خاک برآیید
سماوات بگیرید""")  # Rumi, each half on its own row
    assert (p.bahr, p.standard) == ("هزج مکفوف", "مفاعیل مفاعیل مفاعیل فعولن") and p.confidence > 0.95
    assert [line.cuts[0].feet for line in p.lines] == ["مفاعیل فعولن"] * 2 + ["مفاعیل مفاعیل مفاعیل فعولن"] + ["مفاعیل فعولن"] * 2


def test_the_standard_line_is_a_common_metre():
    p = reader().read("""باد می‌آید ز کوهستان تاریک
برگ می‌ریزد به خاک
ماه می‌تابد به بام خانه‌ها
آب می‌خواند به جوی
شاخه‌ها را می‌تکاند باد پاییز
هیچ کس بیدار نیست""")
    assert Counter(line.cuts[0].feet for line in p.lines)["فاعلاتن فاعلاتن فاعلاتن"] == 2 and p.standard == "فاعلاتن فاعلاتن فاعلن"


def test_lines_that_begin_the_same():  # Sa'di, two lines cut short
    p = reader().read("وه که جدا نمی‌شود\nتا چه شود به عاقبت در طلب تو حال من\nمی‌رسد و نمی‌رسد")
    assert [[c.feet for c in line.cuts] for line in p.lines] == [["مفتعلن مفاعلن"], ["مفتعلن مفاعلن مفتعلن مفاعلن"], ["مفتعلن مفاعلن"]]


def test_a_line_that_leaves_the_metre():
    p = reader().read(POEM + "\nشبی که ماه نباشد چراغ می‌خواهم")
    assert p.bahr == "رمل" and [bool(line.cuts) for line in p.lines] == [True] * 6 + [False]


def test_a_line_alone_gets_no_answer():
    for text in ("جز من و باد", "باد می‌آید ز کوه"):
        p = reader().read(text)
        assert (p.metres, p.bahr, p.standard, p.confidence, p.reason) == ((), None, None, 0.0, "one line")
        assert len(p.lines[0].cuts) > 1 and [c.bahr for c in p.lines[0].cuts] == [b for b, _ in p.bahrs]
        assert max(share for _, share in p.bahrs) < 0.6


def test_a_classical_poem_keeps_its_answer():
    for text in ("بشنو این نی چون شکایت می‌کند\nاز جدایی‌ها حکایت می‌کند",
                 "الا ای آهوی وحشی کجایی\nمرا با توست چندین آشنایی",
                 "به نام خداوند جان و خرد\nکزین برتر اندیشه برنگذرد"):
        p = reader().read(text)
        assert p.metres == aruz.scan_poem(text).metres and all(line.cuts for line in p.lines)
        assert {len(line.cuts[0].pattern) for line in p.lines} == {len(aruz.pattern_for_label(p.metres[0]))}


def test_what_cannot_be_read():
    assert reader().read("").reason == reader().read("metre 12\nmetre 13").reason == "unreadable"
    prose = "این گزارش را وزارت نیرو در هفته گذشته منتشر کرده است\nو بر اساس آن مصرف برق خانگی در پنج استان جنوبی افزایش یافت\nکارشناسان علت را گرمای زودرس می‌دانند"
    p = reader().read(prose)
    assert (p.metres, p.bahr, p.reason) == ((), None, "no metre") and len(p.lines) == 3
