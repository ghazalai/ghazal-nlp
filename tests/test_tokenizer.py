import pytest

pytest.importorskip("tokenizers")

from ghazal_nlp.tokenizer import BYTES, Tokenizer  # noqa: E402

TEXTS = ["", "سلام", "می‌خواهم به خانه‌ی دوستم بروم.", " دو  فاصله \n\nو خط تازه\n", "۱۲۳ و 456 و ٧٨",
         "بِسْمِ اللّهِ", "emoji 🙂, ▁ and <s> stay text", "", "Привет, 你好"]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer()


def test_round_trip(tok):
    for text in TEXTS:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert tok.count(text) == len(ids)
        assert all(i >= BYTES for i in ids)


def test_digits_alone(tok):
    assert tok.count("۱۲۳۴") == 4
    assert tok.count("2026") == 4


def test_controls_are_not_text(tok):
    assert tok.decode([1, *tok.encode("سلام"), 2, *tok.encode(" دنیا")]) == "سلام دنیا"


def test_broken_bytes(tok):
    assert tok.decode([BYTES + 0xD8]) == "�"
