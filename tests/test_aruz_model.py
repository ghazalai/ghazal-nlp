from ghazal_nlp.aruz_model import POINTS, reader

HAZAJ = "مفاعیلن مفاعیلن مفاعیلن مفاعیلن (هزج مثمن سالم)"
HAFEZ = ["الا یا ایها الساقی ادر کأسا و ناولها", "که عشق آسان نمود اول ولی افتاد مشکل‌ها",
         "به بوی نافه‌ای کاخر صبا زان طره بگشاید", "ز تاب جعد مشکینش چه خون افتاد در دل‌ها"]


def test_a_line_is_answered_or_refused_with_its_reason():
    answer = reader().read(HAFEZ[1])
    assert answer.metres == (HAZAJ,) and answer.reason is None and answer.confidence >= POINTS[2]
    assert answer.shares[0][0] == HAZAJ and answer.confidence == answer.verse * answer.shares[0][1]
    assert reader().read("metre 12").reason == "unreadable"
    assert reader().read("این جمله را برای آزمودن نوشته‌ایم و وزنی ندارد").reason == "no metre"


def test_a_poem_is_read_whole():
    poem = reader().poem("\n".join(HAFEZ))
    assert poem.metre == HAZAJ and poem.lead > 0
    assert [line for line, _ in poem.lines] == HAFEZ


def test_the_likeliest_reading_in_a_metre():
    probability, syllables = reader().best(HAFEZ[1], HAZAJ)
    assert 0 < probability < 1 and "".join(s.weights for s in syllables) == "u---" * 4
    assert reader().best(HAFEZ[1], "no such metre") is None



def test_an_overlong_syllable_ends_the_half_of_a_dowri_metre():
    # Shamisa's examples, «عروض و قافیه», pp. 49–50
    assert reader().read("نامه نوشتن چه سود چون نرسد سوی دوست").metres == ("مفتعلن فاعلن مفتعلن فاعلن (منسرح مطوی مکشوف)",)
    assert reader().read("درمان نکردند مسکین غریبان").metres == ("مستفعلن فع مستفعلن فع (متقارب مثمن اثلم)",)
    probability, syllables = reader().best("نامه نوشتن چه سود چون نرسد سوی دوست", "مفتعلن فاعلن مفتعلن فاعلن (منسرح مطوی مکشوف)")
    assert "overlong_as_long" in {d for s in syllables for d in s.devices}

def test_the_table_is_whole():
    assert len(reader().counts) == 837_271
