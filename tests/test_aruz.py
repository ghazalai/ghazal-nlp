from dataclasses import replace
from itertools import product

import pytest

from ghazal_nlp import aruz, aruz_eval
from ghazal_nlp.aruz import (
    DATA, Devices, Inventory, Marks, MetreEntry, Scanner, Scansion, WeightEntry, WeightLexicon,
    dowri_half, pattern_for_label, prepare, scan_poem,
)
from ghazal_nlp.aruz_eval import classify, readings, realizes, weights_of

HAZAJ = "مفاعیلن مفاعیلن مفاعیلن مفاعیلن (هزج مثمن سالم)"
DOBEYTI = "مفاعیلن مفاعیلن فعولن (هزج مسدس محذوف)"
SHAHNAMEH = "فعولن فعولن فعولن فعل (متقارب مثمن محذوف)"
RAMAL = "فاعلاتن فاعلاتن فاعلاتن فاعلن (رمل مثمن محذوف)"
RAJAZ = "مفتعلن مفاعلن مفتعلن مفاعلن (رجز مثمن مطوی مخبون)"
FIRST_PUBLISHED = Devices(ezafe_long=False, tashdid_before_vowel=False, ast_contraction=False)
EL = Devices(tashdid_before_vowel=False)
EVERY_PATTERN = ["".join(p) for n in range(1, 9) for p in product("u-", repeat=n)]


def inventory(*labels, poems=0):
    return Inventory(MetreEntry(label, pattern_for_label(label), "arkan", poems) for label in labels)


@pytest.fixture(scope="module")
def small():
    return inventory(HAZAJ, DOBEYTI, SHAHNAMEH, RAMAL)


@pytest.fixture(scope="module")
def full():
    return Inventory.load()


def read(line, marks=True, devices=EL):
    return readings(prepare(line, marks=Marks() if marks else None), EVERY_PATTERN, devices)


def r(tokens):
    return tuple(tokens.split())


def letter_readings(word):
    skel = prepare(word)
    reach = [set() for _ in range(len(skel) + 1)]
    reach[0].add("")
    for i in range(len(skel)):
        for weights, nxt, _ in aruz._syllables(skel, i, Devices()):
            reach[nxt] |= {prefix + weights for prefix in reach[i]}
    return reach[len(skel)]


def test_feet_expand_to_their_pronunciation():
    assert pattern_for_label("فاعلاتن") == "-u--"
    assert pattern_for_label("مفاعیلن مفاعیلن فعولن") == "u---u---u--"
    assert pattern_for_label("فاعلاتن فاعلاتن فاعلن (رمل مسدس محذوف یا وزن مثنوی)") == "-u---u---u-"
    assert pattern_for_label("فاعلاتن نامعلوم") is None


def test_preparation():
    skel = prepare("يك كتاب")
    assert skel.words == ("یک", "کتاب") and "".join(skel.chars) == "یککتاب"
    assert prepare("می‌رود").words == ("میرود",)
    skel = prepare("دل بر")
    assert (skel.word, skel.initial, skel.final) == ((0, 0, 1, 1), (True, False, True, False), (False, True, False, True))


def test_abstentions_are_named(small):
    scan = Scanner(inventory=small).scan
    assert scan("hello 123").abstention == "non_persian_script"
    assert scan("   ").abstention == "empty_line"
    assert scan("دل").abstention == "length_outside_inventory"


def test_known_hemistichs(small):
    s = Scanner(inventory=small).scan("الا یا ایها الساقی ادر کأسا و ناولها")
    assert s.metres == (HAZAJ,) and s.weights[0] == "u---u---u---u---"
    assert Scanner(inventory=small).scan("بیا ساقی آن می که حال آورد").metres == (SHAHNAMEH,)
    s = Scanner(inventory=small).scan("مرا با توست چندین آشنایی")
    assert s.metres and s.devices and set(s.devices) <= set(aruz.DEVICES)


def test_the_shahnameh_needs_the_conjunction_vav():
    inv = inventory(SHAHNAMEH)
    s = Scanner(inventory=inv).scan("خداوند نام و خداوند جای")
    assert s.metres == (SHAHNAMEH,) and "conjunction_vav" in s.devices
    off = Devices(conjunction_vav=False, ezafe_long=False, tashdid_before_vowel=False)
    assert not Scanner(inventory=inv, devices=off).scan("خداوند نام و خداوند جای").metres


def test_costs_rank_readings(small):
    s = Scanner(inventory=small).scan("الا ای آهوی وحشی کجایی")
    costs = dict(s.candidates)
    assert len(costs) > len(s.metres) and s.licences == min(costs[m] for m in s.metres)
    assert costs[DOBEYTI] == 0 < min(c for m, c in costs.items() if m != DOBEYTI) and s.metres == (DOBEYTI,)
    assert SHAHNAMEH not in costs  # «وحشی» is two syllables, so the line no longer fits it at any cost
    assert aruz.COST[aruz.FINAL] == 0 and aruz.COST[aruz.EBDAL] == 1


def test_a_device_off_abstains_rather_than_guesses(small):
    strict = Scanner(inventory=small, devices=Devices(
        hamze_elision=False, conjunction_vav=False, ezafe_glide=False, silent_vav_after_khe=False,
        overlong_as_long=False, ebdal=False, initial_long=False, tashdid=False))
    lines = ["الا یا ایها الساقی ادر کأسا و ناولها", "به نام خداوند جان و خرد", "مرا با توست چندین آشنایی"]
    assert any(not strict.scan(line).metres for line in lines)


def test_the_inventory(full):
    assert len(full) == 65 and len(Inventory.load(min_poems=1)) == 139
    for e in full.entries:
        assert set(e.pattern) <= {"u", "-"} and e.provenance in {"arkan", "derived", "unexpanded"}
        if e.provenance == "arkan":
            assert e.pattern == pattern_for_label(e.label)
    rubai = [e for e in full.entries if aruz.RUBAI in e.label]
    assert len(rubai) > 1 and any(e.provenance == "derived" for e in rubai)


def test_poems(full):
    assert aruz.hemistichs("عنوان\nالا ای آهوی وحشی کجایی\n\nدل\n") == ["الا ای آهوی وحشی کجایی"]
    poem = "\n".join(["الا یا ایها الساقی ادر کأسا و ناولها", "که عشق آسان نمود اول ولی افتاد مشکل ها",
                      "به بوی نافه ای کآخر صبا زان طره بگشاید", "ز تاب جعد مشکینش چه خون افتاد در دل ها"])
    result = scan_poem(poem, Scanner(inventory=full))
    assert HAZAJ in result.metres and result.support == result.lines == 4
    result = scan_poem("الا ای آهوی وحشی کجایی\nمرا با توست چندین آشنایی\nاین خط ۱۲۳ عدد دارد", Scanner(inventory=full))
    assert (result.lines, result.abstained, result.abstentions) == (2, 1, (("non_persian_script", 1),))
    assert not scan_poem("۱۲۳ این خط عدد دارد و شعر نیست", Scanner(inventory=full)).metres


def test_the_split_is_a_stable_fifth():
    held = [n for n in range(5000) if aruz_eval.held_out(str(n))]
    assert 0.17 < len(held) / 5000 < 0.23


def test_elision_and_the_conjunction_suspend_the_lexicon():
    assert aruz._constrainable_words(prepare("در آن باغ"), Devices()) == [False, False, True]
    assert aruz._constrainable_words(prepare("جان و خرد"), Devices())[:2] == [False, False]


def test_a_pinned_word_prunes_its_other_cuts():
    assert aruz._word_cuts("دل", frozenset({"-"}), Devices()) == frozenset({(0, "-", 2)})
    assert "uu" in letter_readings("دل")
    assert aruz._word_cuts("دل", frozenset({"---"}), Devices()) is None


def test_the_gate(small):
    lexicon = WeightLexicon([WeightEntry("دل", aruz.PINNED, ("-",), 60, 1.0, (("-", 60),))])
    gate = Scanner(inventory=small, lexicon=lexicon)._gate(prepare("دل من"))
    assert gate[0] == frozenset({("-", 2)}) and gate[1] == frozenset() and gate[2] is gate[3] is None
    assert Scanner(inventory=small)._gate(prepare("دل من")) is None


def test_a_half_space_ends_the_first_part_of_a_word():
    scan = aruz.scanner()
    for word in ("خنده‌های", "شعله‌های", "غنچه‌های", "قطره‌های"):
        line = f"{word} گرم او دیوانه کرد"
        assert any(m.startswith("فاعلاتن فاعلاتن فاعلن") for m in scan.scan(line).metres), word
    skel, silent = prepare("خنده‌های", marks=Marks()), (2, "u", 2)
    assert silent not in aruz._word_cuts(skel.words[0], frozenset({"-u--"}), Devices())
    assert silent in aruz._word_cuts(skel.words[0], frozenset({"-u--"}), Devices(), (skel.initial, skel.final))


def test_a_lexicon_that_cannot_fit_backs_off(small):
    line = "الا ای آهوی وحشی کجایی"
    plain = Scanner(inventory=small).scan(line)
    assert "u-uuu" in letter_readings("کجایی")
    wrong = WeightLexicon([WeightEntry("کجایی", aruz.PINNED, ("u-uuu",), 30, 1.0, (("u-uuu", 30),))])
    gated = Scanner(inventory=small, lexicon=wrong)
    assert not gated._search(prepare(line), gated._gate(prepare(line)))
    assert gated.scan(line).metres == plain.metres and not gated.scan(line).gated


def test_what_the_evidence_says_about_a_word():
    assert classify({frozenset({"-", "uu"}): 50, frozenset({"-"}): 50}, 4, 1.0)[:3] == (aruz.PINNED, ("-",), 100)
    dissent = {frozenset({"-"}): 199, frozenset({"u"}): 1}
    assert classify(dissent, 4, 0.99)[:2] == (aruz.PINNED, ("-",))
    assert classify(dissent, 4, 1.0)[0] == aruz.VARIABLE
    assert classify({frozenset({"-", "u"}): 5}, 4, 1.0)[:2] == (aruz.UNDERDETERMINED, ("-", "u"))
    assert classify({frozenset({"u"}): 60, frozenset({"-"}): 40}, 4, 1.0)[:2] == (aruz.VARIABLE, ("-", "u"))
    status, weights, _, support = classify({frozenset({w}): 10 for w in ("-", "u", "--", "uu", "-u")}, 4, 0.99)
    assert (status, weights, len(support)) == (aruz.CONFLICT, (), 5)
    assert not WeightLexicon([WeightEntry("گل", status, weights, 50, 0.0, tuple(support))]).allowed
    once = WeightEntry("دلبر", aruz.PINNED, ("--",), 1, 1.0, (("--", 1),))
    assert not WeightLexicon([once]).allowed and WeightLexicon([once], min_occurrences=1).allowed


def test_the_lexicon_round_trips(tmp_path):
    entries = [
        WeightEntry("دل", aruz.PINNED, ("-",), 64199, 0.9993, (("-", 64154), ("uu", 19871))),
        WeightEntry("به", aruz.VARIABLE, ("-", "u"), 198882, 1.0, (("u", 193137),)),
        WeightEntry("عشق", aruz.CONFLICT, (), 254, 0.0, (("-", 207), ("-u", 206))),
    ]
    aruz_eval.write_weights(entries, {"poems": 99591}, tmp_path / "w.tsv")
    loaded = WeightLexicon.load(tmp_path / "w.tsv")
    assert list(loaded.entries) == entries and loaded.provenance["poems"] == "99591"
    assert "supervised" in loaded.provenance["supervision"] and "development only" in loaded.provenance["split"]


def test_the_shipped_lexicon_keeps_the_plain_reading():
    allowed = WeightLexicon.load().allowed
    assert "--" in allowed["یارم"] and "--" in allowed["دوری"]
    assert "u-" in allowed["الا"] and "-u" in allowed["ماه"]
    s = aruz.scanner().scan("الا ای آهوی وحشی کجایی")
    assert (s.metres, s.licences) == (("مفاعیلن مفاعیلن فعولن (هزج مسدس محذوف یا وزن دوبیتی)",), 0)


def test_votes_and_winners(monkeypatch):
    rubai = "مفعول مفاعیل مفاعیل فعل (وزن رباعی)"
    dobeyti = "مفاعیلن مفاعیلن فعولن (هزج مسدس محذوف یا وزن دوبیتی)"
    costs = {rubai: 3, dobeyti: 9}
    assert aruz.winners({rubai: 10, dobeyti: 10}, costs, 10) == [dobeyti]
    assert aruz.winners({rubai: 4, dobeyti: 4}, costs, 4) == [rubai]
    assert aruz.winners({rubai: 10, dobeyti: 9}, costs, 10) == [rubai]
    line = Scansion("x", metres=("a",), licences=1, candidates=(("a", 1), ("b", 2), ("c", 9)),
                    costs=(("a", 0.6), ("b", 3.2), ("c", 1.0)))
    monkeypatch.setattr(aruz, "VOTE_MARGIN", 1)
    assert aruz.votes(line) == [("a", 0.6), ("b", 3.2)]


def test_licences_are_weighed_by_how_often_poets_take_them():
    scan = aruz.scanner()
    assert aruz.scan_poem("تهی شد ز کینه سر کینه دار", scan).metres == (SHAHNAMEH.replace(")", " یا وزن شاهنامه)"),)
    assert aruz.scan_poem("لعبت بازی پس این پرده هست", scan).metres == ("مفتعلن مفتعلن فاعلن (سریع مطوی مکشوف)",)
    assert aruz.rank_cost(aruz.OVERLONG) > aruz.rank_cost(aruz.EBDAL) > 0 > aruz.rank_cost(aruz.ELIDE)


def test_honorifics_are_not_read():
    scan = aruz.scanner()
    assert scan.scan("تو دیدی چه کردند با مرتضی (ع)").metres == scan.scan("تو دیدی چه کردند با مرتضی").metres
    assert scan.scan("وآنگهی کآن احمد (ص) پاکیزه صوت").metres == scan.scan("وآنگهی کآن احمد پاکیزه صوت").metres


def test_the_article_drops_its_alef_after_a_vowel_and_tanwin_reads_an():
    scan = aruz.scanner()
    line = "اَلا یا اَیُّهَا السّاقی اَدِرْ کَأسَاً و ناوِلْها"
    assert scan.scan(line).metres == scan.scan("الا یا ایها الساقی ادر کاسا و ناولها").metres == (HAZAJ,)
    syllables = [s.letters for s in Scanner(lexicon=None).readings(line)[0].syllables]
    assert syllables[5:8] == ["هاال", "سا", "قی"] and syllables[10:12] == ["کء", "سن"]
    assert "".join(prepare("کَأسَاً رَحمةٌ سِرٌّ", marks=Marks()).chars) == "کءسنرحمهنسرن"

    def dropped(line):
        skel = prepare(line)
        return [skel.words[skel.word[k]] for k in range(1, len(skel))
                if skel.initial[k] and aruz._wasl(skel, k, skel.words[skel.word[k] - 1])]
    assert dropped("فی الحال علی الصباح ایها السّاقی تعالی الله") == ["الحال", "الصباح", "الساقی", "الله"]
    assert dropped("تا الان با الهام او البته یا الهی بیت الحرام") == []


def test_vowel_licences_are_already_in_the_letters():
    assert {"-u-"} <= letter_readings("نگذرد") and "--" in letter_readings("نبود")
    assert "-u" in letter_readings("دلش") and "u-" in letter_readings("سوی")


def test_one_metre_one_label():
    major, minor = "فعلاتن مفاعلن فعلن (خفیف مسدس مخبون)", "فاعلاتن مفاعلن فعلن"
    inv = Inventory([MetreEntry(major, pattern_for_label(major), "arkan", 5836),
                     MetreEntry(minor, pattern_for_label(minor), "arkan", 29)])
    assert inv.pattern_labels[pattern_for_label(minor)] == [major]
    s = Scanner(inventory=inv).scan("هر که در بند زلف یار بود")
    assert s.patterns == (pattern_for_label(minor),) and s.metres == (major,)
    named, bare = "فاعلاتن فاعلاتن فاعلن (رمل مسدس محذوف یا وزن مثنوی)", "فاعلاتن فاعلاتن فاعلن"
    p = pattern_for_label(bare)
    inv = Inventory([MetreEntry(named, p, "arkan", 5501), MetreEntry(bare, p, "arkan", 2)])
    assert inv.pattern_labels[p] == [named] and len(inv) == 2


def test_the_dowri_caesura():
    assert dowri_half(RAJAZ) == 8
    assert dowri_half("مستفعلن فع مستفعلن فع (متقارب مثمن اثلم)") == 5
    for label in (HAZAJ, "مستفعلتن مستفعلتن", "مفعول مفاعیل مفاعیل فعل (وزن رباعی)",
                  "مفاعلن فعلاتن مفاعلن فعلاتن (مجتث مثمن مخبون)"):
        assert dowri_half(label) is None
    dowri = Scanner(inventory=inventory(RAJAZ))
    assert "overlong_as_long" in dowri.scan("از همه کس کناره‌گیر صحبت آشنا طلب").devices
    line = "ای که ز دیده رفته ناگهان دل ما شکسته‌ای"
    assert not dowri.scan(line).metres
    assert Scanner(inventory=inventory(RAJAZ), devices=Devices(caesura=False)).scan(line).metres
    mashkul = inventory("فعلات فاعلاتن فعلات فاعلاتن (رمل مثمن مشکول)")
    assert Scanner(inventory=mashkul).scan("تن آدمی شریف است بجان آدمیت").licences == 3


def test_marks_sit_beside_the_letters():
    assert prepare("مَدِه جامِ") == prepare("مده جام") and prepare("مَدِه جامِ").marks == ()
    marked = prepare("مَدِه جامِ", marks=Marks())
    assert marked.chars == prepare("مده جام").chars and marked.marks == (aruz.FATHA, aruz.KASRA, "", "", "", aruz.KASRA)
    marked = prepare("حلقۀ", marks=Marks())
    assert "".join(marked.chars) == "حلقه" and marked.marks[-1] == aruz.HAMZA
    marked = prepare("خانه‌ها", marks=Marks())
    assert marked.words == ("خانهها",) and marked.final[3] and marked.initial[4] and not prepare("خانه‌ها").final[3]
    for line in ("دل از کفر و دست از خیانت نشست", "خدا سرمایه امید و بیم است"):
        assert Scanner(devices=EL).scan(line) == Scanner(devices=EL, marks=None).scan(line)


def test_each_mark_family():
    assert r("S -") in read("دشتِ من", marks=False) and r("S -") not in read("دشتِ من") and r("- u -") in read("دشتِ من")
    assert r("- - -") in read("دشتِ من") and r("- - -") not in read("دشتِ من", devices=FIRST_PUBLISHED)
    assert r("- u -") in read("جان من", marks=False) and r("- u -") not in read("جانْ من")
    got = read("خانهٔ من")
    assert r("- u -") not in got and {r("- u u -"), r("- u - -"), r("- - -")} <= got
    assert r("- u -") in read("خانه من", marks=False)
    got = read("راهِ من")
    assert r("- u -") in got and r("S -") not in got and r("S -") in read("راه من", marks=False)
    assert {r("- u u -"), r("- - u -")} <= read("شاه یمن", marks=False)
    assert r("- -") not in read("حقا", marks=False) and read("حقّا") == {r("- -")}
    assert r("- u -") in read("دُرِّ من") and r("u u -") not in read("دُرِّ من")
    assert r("- u S") in read("دلّ زاغ") and r("- u S") not in read("دل زاغ", marks=False) and r("-") in read("حقّ")
    assert r("- u -") in read("دیده‌ام") and r("- u -") not in read("دیده‌ام", marks=False)
    assert r("- u -") in read("جان وُ دل") and r("- u -") not in read("جان وَ دل")


def test_licences():
    assert r("u S") in read("بخوان", marks=False, devices=Devices())
    assert r("u S") not in read("بخوان", marks=False, devices=Devices(silent_vav_after_khe=False))
    for line, reading in (("نبشته است", "u - S"), ("حلاوتی است", "u - u S"), ("پنهان ست", "- S")):
        assert r(reading) in read(line, marks=False, devices=Devices())
        assert r(reading) not in read(line, marks=False, devices=Devices(ast_contraction=False))
    skel = prepare("من من من")
    barred = Devices(ebdal_first_foot=False)
    assert r("- - -") in readings(skel, ["uu--"], Devices())
    assert r("- - -") not in readings(skel, ["uu--"], barred) and r("- - -") in readings(skel, ["--uu"], barred)


def test_the_reading_notation():
    assert weights_of("xâ.ne.ye man") == r("- u u -") and weights_of("dast") == r("S")
    assert weights_of("'aq.lē") == r("- -") and weights_of("pa.zi.râ.yĭ") == r("u - - u")
    assert weights_of("mey mowj") == r("- S")
    with pytest.raises(ValueError):
        weights_of("xt")
    assert realizes(weights_of("ma.nam tang.del tâ šo.dam tang.dast"), "u--u--u--u-")
    assert not realizes(weights_of("ma.nam tang.del tâ šo.dam"), "u--u--u--u-")


@pytest.mark.parametrize("name", ["readings-thiesen.tsv"])
def test_every_reading_realises_its_metre(full, name):
    rows = aruz_eval.load_readings(DATA / name)
    assert len(rows) in (505, 34)
    for row in rows:
        assert row["provenance"].startswith("thiesen-1982:p."), row["id"]
        assert any(realizes(weights_of(row["pronunciation"]), p) for p in full.label_patterns[row["metre"]]), row["id"]


def test_the_scanner_reaches_the_readings():
    rows = aruz_eval.load_readings(DATA / "readings-thiesen.tsv")
    assert aruz_eval.score_readings(rows, Scanner())["reading_admitted"] == 499


def test_readings_lay_out_the_scan():
    scan = aruz.scanner()
    line = "دلم جز مهر مه‌رویان طریقی بر نمی‌گیرد"
    best = scan.readings(line)[0]
    assert best.metres == (HAZAJ,) and best.weights == best.pattern == "u---u---u---u---"
    assert "".join(s.weights for s in best.syllables) == best.weights
    assert "".join(s.letters for s in best.syllables) == "دلمجزمهرمهرویانطریقیبرنمیگیرد"
    assert [s.letters for s in best.syllables[:3]] == ["د", "لم", "جز"]
    assert not scan.readings("سلام علیکم")


def test_readings_agree_with_the_scan():
    scanner = aruz.scanner()
    for line in ("یار با ماست، چه حاجت که زیادت طلبیم", "بشنو این نی چون شکایت می‌کند", "به نام خداوند جان و خرد"):
        scan, found = scanner.scan(line), scanner.readings(line)
        assert {m for r in found for m in r.metres} == {m for m, _ in scan.candidates}
        assert found[0].licences == scan.licences
        assert all("".join(s.weights for s in r.syllables) == r.weights for r in found)


def test_nun_after_a_long_vowel_does_not_count():
    """Thiesen §83: جان می‌دهد scans like جا می‌دهد, and it costs no licence."""
    scan = aruz.scanner()
    line = "بشنو این نی چون شکایت می‌کند"
    best = next(r for r in scan.readings(line) if "فاعلاتن فاعلاتن فاعلن" in r.metres[0])
    assert best.licences == 0 and "nun_after_long_vowel" in best.devices
    assert "overlong_as_long" not in best.devices
    off = Scanner(lexicon=scan.lexicon, devices=Devices(nun_after_long_vowel=False)).readings(line)
    assert next(r for r in off if "فاعلاتن فاعلاتن فاعلن" in r.metres[0]).licences == 3


def test_a_common_metre_wins_among_equals():
    rare, common = "مفاعیلن مفاعیلن", "فاعلاتن فاعلاتن"
    tally, costs = {rare: 1, common: 1}, {rare: 0, common: 1}
    assert aruz.winners(tally, costs, 1) == [rare]
    assert aruz.winners(tally, costs, 1, {rare: 8, common: 5503}) == [common]
    assert aruz.winners({rare: 2, common: 1}, costs, 2, {rare: 8, common: 5503}) == [rare]


def test_a_line_alone_names_the_commoner_metre_first():
    line, rare = "به نام خداوند جان و خرد", "مفعول مفاعیل فاعلن"
    entry = lambda label, poems: MetreEntry(label, pattern_for_label(label), "arkan", poems)
    first = lambda *poems: Scanner(inventory=Inventory(map(entry, (SHAHNAMEH, rare), poems))).scan(line)
    common, turned = first(4000, 10), first(10, 4000)
    assert common.metres == (SHAHNAMEH, rare) and common.prior and common.patterns[0] == pattern_for_label(SHAHNAMEH)
    assert turned.metres == (rare,) and not turned.prior
    assert common.licences == turned.licences == 0 < dict(common.candidates)[SHAHNAMEH]
    assert common.candidates == turned.candidates and common.costs == turned.costs


def test_a_rare_metre_that_fits_better_stays_first():
    s = aruz.scanner().scan("گر تیغ بارد در کوی آن ماه")
    assert s.metres == ("مستفعلن فع مستفعلن فع (متقارب مثمن اثلم)",) and not s.prior


def test_short_by_nature_and_the_final_e():
    scan = aruz.scanner(lexicon=False)
    costs = lambda line: {m: c for m, c in scan.scan(line).candidates}
    assert costs("تو را من چشم در راهم شباهنگام")  # تو is short at no cost, Thiesen §74
    assert aruz.prepare("چو").words == ("چو",)
    moves = lambda word: {(w, aruz.device_names(d)) for w, _, d in aruz._syllables(aruz.prepare(word), 0, Devices())}
    assert ("u", ()) in moves("چو") and ("-", ("cho_lengthening",)) in moves("چو")
    assert ("u", ()) in moves("تو") and ("-", ()) in moves("تو")
    assert ("-", ("final_e_lengthening",)) in moves("که") and ("-", ()) in moves("ده")


def test_he_ye_is_the_written_ezafe():
    scan, line = aruz.scanner(), "سلسله‌ی موی دوست حلقه‌ی دام بلاست"
    s, hamze = scan.scan(line), scan.scan(line.replace("‌ی", "ٔ"))
    assert s.metres[0] == "مفتعلن فاعلن مفتعلن فاعلن (منسرح مطوی مکشوف)"
    assert (s.candidates, s.costs) == (hamze.candidates, hamze.costs)
    assert {"".join(y.letters for y in r.syllables) for r in scan.readings(line)} == {"سلسلهیمویدوستحلقهیدامبلاست"}
    assert prepare("خانه‌ای").chars == tuple("خانهای")
    assert prepare("بِه‌یَک", marks=aruz.Marks()).chars == tuple("بهیک")  # a ی with its own vowel is a letter


def test_a_closing_falan_ranks_as_a_usual_form():
    scan, metre, cost = aruz.scanner(), "فعلاتن فعلاتن فعلاتن فعلن (رمل مثمن مخبون محذوف)", aruz.RANK_COST
    closing, inside = scan.scan("مژده‌ای دل که مسیحا نفسی می‌آید"), scan.scan("دوش دیدم که ملایک در میخانه زدند")
    assert closing.metres[0] == inside.metres[0] == metre
    assert dict(closing.costs)[metre] == round(cost[aruz.INITIAL] + cost[aruz.ELIDE] + aruz.CLOSING, 1)
    assert dict(inside.costs)[metre] == round(cost[aruz.INITIAL] + cost[aruz.FINAL] + cost[aruz.EBDAL], 1)
    assert dict(closing.candidates)[metre] == dict(inside.candidates)[metre] == 2


def test_a_metre_ranks_by_the_most_usual_of_its_cheapest_readings():
    scan, line = Scanner(inventory=inventory(SHAHNAMEH)), "میازار موری که دانه‌کش است"
    assert dict(scan.scan(line).costs) == {SHAHNAMEH: aruz.RANK_COST[aruz.ELIDE]}
    assert [y.letters for y in scan.readings(line)[0].syllables][-3:] == ["دا", "نهک", "شاست"]


def test_a_shortened_az_is_no_ezafe():
    moves = {(w, aruz.device_names(d)) for w, _, d in aruz._syllables(aruz.prepare("ز"), 0, Devices())}
    assert ("u", ()) in moves


def test_the_last_word_of_a_hemistich_takes_no_ezafe():
    scan = aruz.scanner()
    assert all("ezafe" not in r.syllables[-1].devices for r in scan.readings("این کوزه چو من عاشق زاری بوده‌ست"))
    assert ("u", ("ezafe",)) in {(w, aruz.device_names(d)) for w, _, d in aruz._syllables(aruz.prepare("دل"), 1, Devices())}
    quatrain = "این کوزه چو من عاشق زاری بوده‌ست\nدر بند سر زلف نگاری بوده‌ست\nاین دسته که بر گردن او می‌بینی\nدستی‌ست که بر گردن یاری بوده‌ست"
    assert aruz.RUBAI in aruz.scan_poem(quatrain, scan).metres[0]


def test_nearest_finds_the_break():
    scan, pattern = aruz.scanner(), "-u---u---u-"
    plain = scan.nearest("از جدایی‌ها حکایت می‌کند", pattern)
    assert not any(s.fault for s in plain.syllables) and plain.licences == 0
    added = scan.nearest("کز نیستان تا مرا از بن ببریده‌اند", pattern)
    assert [s.letters for s in added.syllables if s.fault == "extra_syllable"] == ["را", "از"]
    assert {s.fault for s in scan.nearest("از جدایی‌ها حکایت کند", pattern).syllables} >= {"unusual_reading"}
    whole = scan.nearest("در میکده مست و رند و قلاش", "--uu-u-u--")
    assert not any(s.fault for s in whole.syllables) and 0 < whole.licences < aruz.BREAK
    assert scan.nearest("۱۲۳", pattern) is None


def test_sakta_marks_shamisas_examples():
    scan = aruz.scanner()
    feet = "مفعول مفاعیل مفاعیل فعولن".split()
    label = "مفعول مفاعیل مفاعیل فعولن"
    line = next(r for r in scan.readings("محسوس شنیدم من، آواز بریدن") if any(m.startswith(label) for m in r.metres))
    assert [(line.syllables[k].letters, level) for k, level in aruz.sakta(line, tuple(feet))] == [("من", "heavy")]
    plain = next(r for r in scan.readings("دلم جز مهر مه‌رویان طریقی بر نمی‌گیرد"))
    assert aruz.sakta(plain) == []


def test_a_zero_width_space_is_no_grapheme():
    assert aruz.scanner().scan("نام\u200bهای خدا بر او خواندی").abstention is None


def test_the_lexicon_keeps_two_shorts_beside_a_long():
    assert aruz_eval.with_two_shorts(("--",), [("--", 100), ("uu-", 60), ("-uu", 55)]) == ("--", "uu-")
    assert aruz_eval.with_two_shorts(("--",), [("--", 100), ("uu-", 40)]) == ("--",)
    scan = aruz.scanner()
    assert scan.lexicon.allowed["نکند"] == {"--", "uu-"}
    best = scan.readings("چون تفاخر نکند این همه زیور دارد")[0]
    assert [(s.letters, s.weights) for s in best.syllables if s.word == 2] == [("ن", "u"), ("ک", "u"), ("ند", "-")]


def test_a_noun_the_lexicon_has_as_a_preposition_takes_an_ezafe():
    """Ahli Shirazi's «سحر حلال», each line in two metres."""
    scan = aruz.scanner()
    for line in ("ای همه عالم بر تو بی شکوه", "شوکت خاک در تو بیش کوه"):
        assert {"مفتعلن مفتعلن فاعلن", "فاعلاتن فاعلاتن فاعلن"} <= {m.split(" (")[0] for m in dict(scan.scan(line).candidates)}
    assert scan.lexicon.allowed["بر"] == {"-"}


def test_an_overlong_ends_the_half_of_a_common_metre_free():
    """Shamisa, «عروض و قافیه», pp. 42 and 49–50."""
    line, feet = "شمع بخواهد نشست بازنشین ای غلام", "مفتعلن فاعلن مفتعلن فاعلن"
    common, rare = (Scanner(inventory=inventory(feet, poems=n)).readings(line)[0] for n in (aruz.COMMON, 5))
    assert (common.licences, rare.licences) == (0, 1) and common.weights == common.pattern
    assert [s.letters for s in common.syllables if "final_syllable_free" in s.devices] == ["شست", "لام"]


def test_a_vav_or_ye_after_a_written_fatha_is_long():
    moves = lambda word: {w for w, k, _ in aruz._scanner_moves(prepare(word, marks=Marks()), 0, Devices()) if k == 2}
    assert "u" in moves("نو") and "u" not in moves("نَو") | moves("پَی")


def test_the_vav_of_tui_is_short_by_nature():
    moves = lambda word: {(w, aruz.device_names(d)) for w, k, d in aruz._scanner_moves(prepare(word), 0, Devices()) if k == 2}
    assert ("u", ()) in moves("تویی") & moves("دویی") & moves("توئی")
    assert ("u", ()) not in moves("گویی") and ("u", ("long_vowel_shortening",)) in moves("گویی")


def test_a_vav_after_a_vowel_is_no_ezafe():
    moves = lambda line, at: {(w, aruz.device_names(d)) for w, k, d in aruz._scanner_moves(prepare(line), at, Devices()) if k == at + 1}
    assert ("u", ()) in moves("غمی و", 2) | moves("غمی و دلی", 3)
    assert ("u", ()) not in moves("کتاب و دلی", 4)


def test_old_licences_are_marked_and_come_last():
    assert {licence: form for form, _, licence in aruz.old_forms("u--u--u--u-")} == {
        "old_short_added": "uu--u--u--u-", "old_short_dropped": "--u--u--u-", "old_long_dropped": "u--u--u--u"}
    assert ("-uu--uu-", 0, "old_foot_exchanged") in aruz.old_forms("-uu-u-u-")
    line = "که توانا بود هر که دانا بود"  # Ferdowsi's hemistich with a short before it
    found = Scanner(inventory=inventory(SHAHNAMEH)).scan(line)
    assert found.abstention and not found.metres and found.old == (SHAHNAMEH,)
    scan = aruz.scanner()
    plain, both = scan.readings(line), scan.readings(line, old=True)
    assert both[:len(plain)] == plain and not any(r.old for r in plain) and all(r.old for r in both[len(plain):])
    best = both[len(plain)]
    assert best.pattern == pattern_for_label(SHAHNAMEH) and best.devices == ("old_short_added",)
    assert best.licences < plain[0].licences and best.metres[0] not in scan.scan(line).metres
    assert len({r.pattern for r in both}) == len(both)


def test_a_long_opens_the_line_for_a_short_only_in_failatun():
    """Vahidian Kamyar, «بررسی منشأ وزن شعر فارسی», pp. 50, 52, 62 and 115."""
    khafif = Scanner(inventory=inventory("فعلاتن مفاعلن فعلن (خفیف مسدس مخبون)"))
    assert "initial_long" in khafif.scan("هر که در بند زلف یار بود").devices
    dobeyti, long = Scanner(inventory=inventory(DOBEYTI)), "ما را با توست چندین آشنایی"
    assert dobeyti.scan("مرا با توست چندین آشنایی").metres and not dobeyti.scan(long).metres
    first = dobeyti.nearest(long, pattern_for_label(DOBEYTI)).syllables[0]
    assert (first.weights, first.fault) == ("u", "long_for_short")


def test_an_overlong_as_one_long_counts_twice_inside_the_line():
    """Usual only up to Daqiqi: the same book, p. 152."""
    s = Scanner(inventory=inventory("مفعولن")).scan("دست من را")
    assert s.licences == 2 and s.devices == ("overlong_as_long",)
