from ghazal_nlp import language, mcp_tools

HAFEZ = ["الا یا ایها الساقی ادر کأسا و ناولها", "که عشق آسان نمود اول ولی افتاد مشکل‌ها",
         "حضوری گر همی‌خواهی از او غایب مشو حافظ", "متی ما تلق من تهوی دع الدنیا و اهملها"]
SAEB = ["آچماگیل آغزین گورنده خال مشکین دانه سی", "اگمه باش پرگار تک هر نقطه یه دوران ایچون",
        "یولداش اولدورکیم قارا گونلرده یولدان چیخماسون", "کسمه یولداشدان خضر تک چشمه حیوان ایچون"]


def test_a_line_read_alone():
    assert [language.line(line) for line in HAFEZ] == ["ar", "fa", "fa", "ar"]
    assert language.line("منی جاندان اوساندیردی جفادان یار اوسانمازمی") == "tr"
    assert language.line("") == language.line("metre 12") == "fa"


def test_a_line_goes_with_its_poem():
    assert [language.line(line) for line in SAEB] == ["tr", "fa", "tr", "tr"]
    assert language.poem(SAEB) == ["tr"] * 4
    assert language.poem(SAEB[:3]) == ["tr", "fa", "tr"]
    assert language.poem(HAFEZ) == ["ar", "fa", "fa", "ar"]


def test_the_note_stands_beside_the_scan():
    lines = mcp_tools.scanned("\n".join(SAEB))["lines"]
    assert [line["language"] for line in lines] == ["tr"] * 4 and all(line["metres"] or line["abstention"] for line in lines)
    assert all(line.endswith("reads as Turkish") for line in mcp_tools.scanned("\n".join(SAEB), compact=True)["lines"])
    assert "reads as" not in "".join(mcp_tools.scanned(HAFEZ[1], compact=True)["lines"])


def test_the_table_is_whole():
    assert len(language.table()) == 381_579
