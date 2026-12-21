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
    assert hashlib.sha256(b"".join(rows)).hexdigest() == "58d7f221bafef2b9648be9f080f55220e0d612479d75ef1fb440e15cdbca5f6d"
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
