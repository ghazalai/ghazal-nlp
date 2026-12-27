import hashlib
import json
from pathlib import Path

import pytest

from ghazal_nlp import aruz, aruz_model, aruz_rare
from ghazal_nlp.aruz_rare import Rare, metres, reader

HERE = Path(__file__).parent
SITE = json.loads((HERE / "aruz-rare-site.json").read_text(encoding="utf-8"))


def test_the_list_is_the_sites():
    rows = [x for x in (aruz_rare.DATA / "aruz-rare.tsv").read_bytes().splitlines(keepends=True) if not x.startswith(b"#")]
    assert hashlib.sha256(b"".join(rows)).hexdigest() == "4a322cfd40f5abab3d3abf376506ac2c1be25bc90baea73aec854ecf138af329"
    assert len(metres()) == 586 and not set(metres()) & set(aruz.scanner().inventory.pattern_labels)
    assert metres()["-u--u--u--"].standing == "A"  # «افسانه»


@pytest.mark.parametrize("case", SITE, ids=range(len(SITE)))
def test_the_answers_are_the_sites(case):
    r, rare = reader().read(case["text"]), case["rare"]
    assert (r.metre, r.sure) == ((rare["pattern"], rare["answer"]) if rare else (None, False))
    assert [r.metre and metres()[r.metre].standing] == [rare and rare["standing"]]
    if r.possible:
        assert [x and {"metres": [{"pattern": m, "standing": metres()[m].standing} for m in x], "common": c} or None for x, c in zip(r.possible, r.common)] == case["lines"]
    else:
        assert not any(case["lines"])


def test_aruz_models_answers_do_not_move():
    a, lines = aruz_model.reader(), [x for case in SITE[:40] for x in case["text"].split("\n")]
    before = [a.read(x) for x in lines]
    for case in SITE[:40]:
        reader().read(case["text"])
    assert [a.read(x) for x in lines] == before


def test_what_cannot_be_read():
    assert reader().read("") == Rare(None, False, (), ())
    assert reader().read("metre 12\nmetre 13\nmetre 14") == Rare(None, False, (), ())


def test_metre_list():
    lines = (aruz_rare.DATA / "metre-list.tsv").read_text(encoding="utf-8").splitlines()
    rows = [x.split("\t") for x in lines if not x.startswith("#")]
    head, rows = rows[0], rows[1:]
    assert head == ["id", "pattern", "syllables", "break", "standing", "name", "source", "page", "feet", "feet source", "feet page"]
    assert len(rows) == 788 and len({r[1] for r in rows}) == 788
    assert all(set(r[1]) <= {"u", "-"} and int(r[2]) == len(r[1]) and r[6] for r in rows)
    assert set(metres()) <= {r[1] for r in rows}
    assert {r[1] for r in rows if r[4] == "A"} >= {"--u--u-u--", "-uu-u-u--u-", "u-u-uu--u-u--", "u--u---u--u-u-"}
    at = {r[1]: (r[3], r[6], r[7]) for r in rows}
    assert at["-u-u--u-u--u-u--u-u-"][0] == "5+10+15" and at["u-u-u-u-u-u-u-u-"][0] == "8"
    assert at["uu---uu---"] == ("5", "khanlari-1367", "229") and at["uu--uu---"] == ("", "tabibzadeh-1401", "241")
