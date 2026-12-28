# ghazal-nlp

NLP tools for Farsi and its variations, python standard library were possible.
Site: [ghazalai.ir](https://ghazalai.ir)

```sh
pip install ghazal-nlp
ghazal-nlp scan "یار با ماست، چه حاجت که زیادت طلبیم"
ghazal-nlp verb "نمی‌گفتند برمی‌دارد"
ghazal-nlp conjugate گفتن --tense past --aspect imperfective --person 1 --number plur
ghazal-nlp check "آنها کتاب ها را میخوانند"
```

## For agents

I check spacing, half-spaces, punctuation, Arabic letters and digits with the package's rules. It runs offline, without a key. I ship no spelling tables; the [hosted API](https://ghazalai.ir/docs/) adds spelling checks, spoken-form suggestions and consistency checks.

For a pre-commit gate, save this as `.git/hooks/pre-commit` and run `chmod +x .git/hooks/pre-commit`:

```sh
#!/bin/sh
exec ghazal-nlp check --file notes.md --json
```

Run the same command in CI. Repeat `--file` for more files; `--file -` reads stdin. Exit status is `0` below `--fail-on`, `1` at or above it, and `2` for a usage or file error. The default threshold is `error`; `--fail-on style` includes advice and style too.

Markdown files (`.md`, `.markdown`, or `--format markdown`) keep code, URLs, HTML tags, front matter and markup out of the check. Visible link labels stay prose. Offsets count Unicode code points in the original file, end exclusive.

`ghazal-nlp fix --file notes.md` prints the corrected text; `--write` saves it. Only errors with one suggestion are applied. Check again to review what remains. Every result command takes `--json`; check and fix return one JSON object per file.

For a local MCP client:

```json
{"mcpServers":{"ghazal":{"command":"ghazal-nlp","args":["mcp"]}}}
```

Use `tools/list` for the supported fields. The local tools need no network or key and have no spelling tables. MCP verse answers give metre; use `rhyme --form` for rhyme. The hosted API also provides verse confidence and rhyme inference.

## Tools

### `aruz`: classical metre

Persian doesn't write short vowels, the ezāfe or gemination, so one written
hemistich can be read several ways. The scanner tries those readings against
76 weight patterns (65 metres, the ones at least five Ganjoor poems use). For each line it returns the likeliest
metre and then the cheapest ones, every other metre that fits along with the licences it needs (hamze
elision, و read short, ابدال, an overlong syllable read long, …), or an
abstention with a reason. Harakat, shadda, the ezāfe hamza and ZWNJ written by
the editor are used as constraints. After an Arabic word ending in a vowel, like
ایها in «ایها السّاقی», «ال» loses its alef, and a tanwin the editor wrote reads
as ن. A poem gets the metre most of its lines
fit; among equals, the one with the lowest licence cost and more poems behind
it, where each licence has its own cost, fitted on held-out poems that no number
below uses. Honorifics like (ع) are left out of the scan.

A line alone often fits two metres about as well, and then the one more poems
use comes first; a rare metre that fits clearly better stays ahead. `s.prior` is
true when only that put a metre first: take it as probable. On 22,426 lines of
held-out poems, each scanned alone, the first metre is the poem's for 80.4%:
84.1% where `prior` is false, 58.1% where it's true. How much the poems weigh
was chosen on these lines.

```python
from ghazal_nlp import aruz
s = aruz.scanner().scan("یار با ماست، چه حاجت که زیادت طلبیم")
s.metres, s.weights, s.devices, s.candidates
aruz.scanner().readings("یار با ماست، چه حاجت که زیادت طلبیم")[0].syllables  # which letters fill which slot
aruz.scan_poem("بشنو این نی چون شکایت می‌کند\nاز جدایی‌ها حکایت می‌کند").metres
```

Tested on 2,000 held-out Ganjoor poems (32,084 hemistichs) against Ganjoor's
metre labels. The held-out poems are a fixed fifth, chosen by poem id.

| | rules only | with the weight lexicon |
|---|---:|---:|
| gold metre among the answers | 98.9% | 96.3% |
| gold metre among the cheapest | 79.5% | 86.3% |
| metres per hemistich | 2.00 | 1.40 |
| poem gets exactly the gold metre | 93.5% | 97.0% |
| abstained | 0.08% | 0.08% |

The weight lexicon (`data/weights.tsv`) is learned from the labels of the
other four fifths, so that column is supervised. The rules-only column isn't,
apart from the 23 licence costs.
With the editors' marks removed (`--stripped`), a poem gets exactly the gold
metre 93.6% of the time with rules only and 96.9% with the lexicon.
Holding out whole poets instead of poems (`--by poet`, 2,000 poems by poets
the lexicon never saw), that's 94.4% and 96.9%.

A few lines are enough for most poems. On 2,000 other held-out poems (the next 2,000 in
the same shuffle), reading only their opening lines, the exact metre comes out:

| hemistichs given | 1 | 2 | 3 | 4 | 8 | whole poem |
|---|---:|---:|---:|---:|---:|---:|
| exact metre | 87.7% | 93.6% | 95.6% | 95.7% | 96.6% | 96.9% |
| wrong | 12.3% | 6.4% | 4.4% | 4.3% | 3.4% | 3.1% |

On single couplets with no poem around them it's much weaker. On the 12,713
couplets of [Ganjoor-Rhythm-Bench](https://huggingface.co/datasets/farbodbij/Ganjoor-Rhythm-Bench)
(40 metres), the rules alone give exactly the gold metre for 63.4%. With the
lexicon, on the 2,553 couplets from held-out poems, that's 77.4%.

On those couplets, next to [an XLM-R metre classifier](https://huggingface.co/katomyomachia/xlm-roberta-persian-meter)
(35 metres, trained on Ganjoor hemistichs; its card reports 98% on a tenth of
its own data):

| exact metre per couplet | couplets | XLM-R | `aruz` with the lexicon | always the commonest metre |
|---|---:|---:|---:|---:|
| all held-out | 2,553 | 61.8% | 77.4% | 4.0% |
| metre the model knows | 2,204 | 71.6% | 80.9% | 4.6% |
| … and no hemistich in its training data | 2,041 | 70.8% | 80.2% | 4.3% |

On lone couplets in its own metres `aruz` is about 9 points ahead, and across all
metres about 16, since 13.7% of the couplets are in metres the classifier can't
answer. The GPT2-fa classifier reported at 90.4%
([kasraSMD/Persian-Poetry-Rhythm-Detection](https://github.com/kasraSMD/Persian-Poetry-Rhythm-Detection))
isn't here: its weights are behind a Google sign-in.

Thiesen's *Manual of Classical Persian Prosody* scans 505 classical hemistichs; the
scanner reaches his exact weights for 499 of them.

Where a line leaves the metre, `nearest` reads it in a given pattern with the
fewest breaks and marks each one on its syllable. `sakta` marks where a line
fits but the ear may stumble, after Shamisa's chapter «سکتهٔ عروضی»: an ابدال
before the last syllable, heavy where it crosses two feet or sits next to
another licence.

```python
s = aruz.scanner()
s.nearest("کز نیستان تا مرا از بن ببریده‌اند", "-u---u---u-")  # each Syllable has .fault
aruz.sakta(s.readings("ز قدر و رتبت، سر بر ستارگان ساید")[0])  # [(syllable index, "light" or "heavy"), …]
```

On 800 lines from held-out poems, each with one word dropped, added or swapped,
and the same 800 untouched, scored against the median licences of their poem's
first eight hemistichs:

| | broken | untouched |
|---|---:|---:|
| no reading in the poem's metre | 40.6% | 2.0% |
| no reading, or at least 3 licences above the median | 58.0% | 5.2% |

So about four in ten broken lines still scan, because the licences are
generous. Where `nearest` marked a break, it was on the changed word 45.5% of
the time and within one word 79.8%. On the 11 lines of Shamisa's chapter tried,
`sakta` lands on the word he names in 9. It marks 10.8% of Hafez's lines (4.0%
heavy) and 18.0% of Masud Sa'd's (10.8% heavy). The direction agrees with
Shamisa, but he finds only a few in Hafez, so it over-marks. This paragraph and
the table above it were measured on 0.7.0.

```sh
ghazal-nlp ganjoor <snapshot> > poems.jsonl
ghazal-nlp aruz-eval poems.jsonl [--no-lexicon] [--stripped]
ghazal-nlp aruz-derive poems.jsonl --out ghazal_nlp/data
ghazal-nlp aruz-derive poems.jsonl --by poet --out poet/
ghazal-nlp aruz-eval poems.jsonl --by poet --weights poet/weights.tsv
ghazal-nlp aruz-baselines benchmark.jsonl xlmr.jsonl
```

### `aruz_model`: one metre, and how sure

The scanner lists every metre a line admits and counts licences, so prose that
half fits and a line with a word missing still get a metre. `aruz_model` gives
each of the scanner's choices a probability instead: which syllable a word
takes at each letter (a word it hasn't seen is read by words spelled like it),
whether an ezāfe glide follows a word, how often a long stands for two shorts.
They're learned from 102,363 Ganjoor poems with a metre label, outside the
held-out fifth. A line gets one metre, or two when the line alone can't tell
them apart, or a refusal with its reason: `unreadable`, `no metre` or
`several metres`. Standard library only; the first use builds a table (kept in
`GHAZAL_NLP_CACHE`, if set).

```python
from ghazal_nlp import aruz_model

r = aruz_model.reader()
a = r.read("که عشق آسان نمود اول ولی افتاد مشکل‌ها")
a.metres, a.confidence, a.reason  # one or two metres and how sure; () and the reason for a refusal
r.read(line, wrong=1)             # at most 1 answer in 100 wrong; the default allows 2
r.poem(text).metre                # a poem's lines read together
r.best(line, metre)               # the likeliest reading in a metre: its probability and syllables
```

Tested once on lines it hadn't seen: verse from the held-out poems, and lines
with no metre. The gold is Ganjoor's label; where the model's metre for
the whole poem wasn't the label I read the poem, and corrected the label or
left its lines out. Of 100 lines of each kind:

| | answered, 2 in 100 | wrong | answered, 1 in 100 | wrong |
|---|---:|---:|---:|---:|
| classical verse (2,992 lines) | 78.9 | 0.3 | 47.2 | 0.0 |
| verse in rare metres (889) | 62.0 | 1.1 | 27.4 | 0.0 |
| stanza poems (1,500) | 74.2 | 0.2 | 37.2 | 0.2 |
| verses quoted in prose works, labels not checked (1,500) | 75.6 | 3.3 | 44.4 | 1.1 |
| songs, labels not checked (270) | 69.7 | 3.3 | 37.0 | 1.1 |

Any metre is wrong for a line that has none. Of 100 such lines, given a metre:

| | 2 in 100 | 1 in 100 |
|---|---:|---:|
| a verse with a word dropped (1,000 lines) | 11.9 | 3.9 |
| … with a word of the next line added (1,000) | 6.3 | 2.3 |
| … with two neighbouring words exchanged (1,000) | 17.7 | 8.7 |
| classical prose (1,500) | 2.2 | 0.5 |
| rhymed prose (1,000) | 2.7 | 0.5 |
| modern prose (1,500) | 1.1 | 0.1 |

In a mix of 85 classical lines to 15 with no metre, 1.9 of 100 answers were
wrong at the first setting and 1.1 at the second. Of the 78.9 classical lines
answered, 13.6 get two metres. Most refusals of real verse are `no metre`
(13.9 of 100 classical lines against 7.1 `several metres`): telling verse from
prose is the weaker half. A changed line often still scans, a dropped و or two
words of one weight, and I haven't read which of those do.

On 4,000 other poems read whole, the model's metre wasn't Ganjoor's label for
37. I read the 37: 32 labels are wrong, 4 poems are two poems or two metres
under one label, and 1 is in a metre outside the list, where the model gives a
neighbour. `scan_poem` is wrong on 58 of the same poems. The poems where the
model and the label agree weren't read. It knows the scanner's 65 metres and
answers a line in any other with a neighbour; a poem in two metres gets one.

Since 0.19.0, in a metre made of two equal halves (منسرح مطوی مکشوف، مضارع
مثمن اخرب and the like), an overlong syllable that ends the first half may fill
its last place, its extra consonant not counted, as at a hemistich's end
(Shamisa, «عروض و قافیه», pp. 49–50). The tables above are of 0.17.0. I tested
the change once on 4,000 poems none of my tests had used, against 0.17.0:

| | 0.17.0 | 0.19.0 |
|---|---:|---:|
| lines of the 111 poems in such metres, answered at 2 in 100 | 67.8 | 75.9 |
| … wrong | 1.8 | 1.9 |
| all 40,275 lines, answered at 2 in 100 | 78.4 | 78.6 |
| … wrong | 0.82 | 0.82 |
| all 40,275 lines, answered at 1 in 100 | 47.1 | 47.0 |
| poems whose metre isn't the label | 42 | 42 |

The scanner itself is unchanged: given the same reading, it let rare metres of
two halves take single lines of common ones.

### `aruz_rare`: metres beyond the common list

The scanner and `aruz_model` know the 65 metres at least five Ganjoor poems use.
Poets have used many more, Nima's «افسانه» among them, and the books on prosody
list others. `aruz_rare` holds 586 more weight patterns of 8 syllables or more
and says when a text may be in one, so you can check your own poem in a metre
the other tools don't know.

```python
from ghazal_nlp import aruz, aruz_rare

r = aruz_rare.reader().read("چکنم حدیث شکر چو لبت گزیدم\nچکنم نبات مصری چو شکر مزیدم")
r.metre, r.sure                                  # ("uu-u-u--uu-u--", True)
aruz_rare.metres()[r.metre].source               # where the pattern is known from
r = aruz_rare.reader().read("گزیدم چکنم لبت حدیث چو شکر")
r.possible, r.common                             # for each half-line, the rare metres it may be in, and the nearest common one
aruz.scanner().nearest(line, "-u--u--u--")       # a line held against a pattern; each Syllable has .fault
```

A couplet is given a metre when both half-lines allow it, it has 9 syllables or
more, no common metre fits the two together better and no other rare metre comes
near. A poem is given one when it beats every
common metre over the lines read together; under 13 half-lines `sure` is False.
A single half-line is never given one, only the metres it may be in.
`aruz_model`'s own answers don't change.

`standing` says how well a pattern is known: `A` has whole poems, `B` a line or a
place in a book's list, `C` no known poem. Of 100 of each kind:

| | half-lines that list a rare metre | couplets given one |
|---|---:|---:|
| verse in common metres (2,000 couplets) | 2.0 | 0.05 |
| … with a word dropped, added or moved (3,000) | 29.4 | 0.1 |
| … with the words shuffled (1,000) | 23.4 | 0.7 |
| classical prose (1,000 pairs) | 11.0 | 0 |
| modern prose (500 pairs) | 1.2 | 0 |

So what it lists is a possibility, not an answer: a common line with a mistake
often fits some rare metre.

On 1,220 couplets that books on prosody quote for these metres (Shams Qays,
Khanlari, Najafi and Abolhasani), it gives 70 in 100 the book's metre, 3 another
one and 27 none. I set the rule on these same couplets, so expect a little less
on new ones.

`ghazal_nlp/data/metre-list.tsv` lists every pattern I know of, common and rare,
short ones too: 788 of them, each with one place it can be checked (a book and
page, or a Ganjoor label) and no verses. The 121 without a `standing` aren't
judged yet, so `aruz_rare` leaves them out.

### `aruz_free`: free verse

A free (Nimaic) poem keeps one metre, but each line takes as much of it as it
wants, down to a single foot, so the scanner's whole metres miss most of its
lines. `aruz_free` reads the poem together and says which bahr it keeps, what
its standard line is and how much of it each line takes.

```python
from ghazal_nlp import aruz_free

r = aruz_free.reader()
p = r.read("باد می‌آید ز کوه\nکوچه خاموش است\nماه می‌تابد به بام خانه‌ها\nهیچ کس بیدار نیست")
p.bahr, p.standard, p.confidence  # ("رمل", "فاعلاتن فاعلاتن فاعلن", 1.0)
p.lines[1].cuts[0].feet           # "فاعلاتن فع"; cuts is empty where a line leaves the metre
r.read("جز من و باد").bahrs       # (("رمل", 0.274), ("خفیف", 0.227), …)
```

Give it the poem one line to a row. A line alone fits cuts of many metres, so it
gets no answer, only its cuts and the share of each bahr. A poem that fits no
bahr well enough gets none either, and `p.reason` says so. `p.metres` is
`scan_poem`'s answer, for a poem in whole lines or one whose standard line is
that long. It knows 17 bahrs (`aruz_free.BAHRS`).

I took 600 held-out Ganjoor poems the scanner reads in their own metre and cut
about two in three of their lines short at random. From twelve lines it gets the
bahr of 585, from three 518, from two 455. With twelve, 86.7% of the lines get
the right cut, with فاعلاتن and فعلاتن at the head counted as one. On 18 poems
by Nima that nothing here was tuned on, against the feet Hamid Hasani's
«موسیقی شعر نیما» (1371) gives their lines, the bahr is right for 16, wrong for
one, and one gets no answer; 94 of their 143 lines get his feet.

It doesn't tell verse from prose: of 900 texts of eight prose lines, 482 got a
bahr. Ask `aruz_model` first if you aren't sure. A row that holds two metres is
read as one long line, and a poem that changes its metre gets one.

### `rhyme`: qāfiya and radif

Give it a poem, one hemistich per line, and its form (ghazal, qasida, qeta,
masnavi, robai, dobeyti, mostazad). It finds the radif, the words every rhyming
hemistich ends with, and the qāfiya, the letters before the radif that they
share. It also gives each line's rhyme word, flags any line that misses the
rhyme, and lists rhyme words used twice, with the two lines and how many
couplets apart they are. The even hemistichs decide the rhyme, and the opening
one is checked against them, since a robāʿī's first line doesn't have to rhyme.
Any other first hemistich that rhymes too is listed in `inner`. A masnavi gets
one rhyme per couplet, and a mostazad two: one for its lines and one for the
short pieces after them. Matching is on letters only: harakat, ZWNJ and
punctuation don't count, and an ezāfe هٔ counts as هی.

```python
from ghazal_nlp import rhyme
r, = rhyme.scan(["دلم جز مهر مه‌رویان طریقی بر نمی‌گیرد", "ز هر در می‌دهم پندش ولیکن در نمی‌گیرد",
                 "خدا را ای نصیحتگو حدیث ساغر و می گو", "که نقشی در خیال ما از این خوشتر نمی‌گیرد"], "ghazal")
r.qafiya, r.radif, r.words  # ر, نمی‌گیرد, (بر, در, خوشتر)
```

Tested against the rhyme letters Ganjoor gives on the held-out fifth of its
poems:

| | poems | same rhyme letters as Ganjoor | abstained |
|---|---:|---:|---:|
| ghazal | 12,293 | 97.5% | 0.8% |
| qasida | 1,563 | 92.5% | 2.0% |
| qeta | 1,621 | 95.1% | 2.6% |
| robāʿī | 4,750 | 98.8% | 0.1% |
| dobeyti | 79 | 96.2% | 0% |

Ganjoor has no rhyme letters for a masnavi; 98.5% of the 96,707 held-out
masnavi couplets rhyme. Most of the disagreements are poems where one line
misses the rhyme: Ganjoor keeps only what every line shares, while I keep what
nearly all of them share and flag the odd line out.

```sh
ghazal-nlp rhyme --form ghazal < poem.txt
ghazal-nlp ganjoor <snapshot> > poems.jsonl
ghazal-nlp rhyme-eval poems.jsonl [--misses 20]
```

### `figures`: what a verse or a sentence does

`figures.find` reads a poem's hemistichs and names the آرایه‌ها it sees, with the words each one rests on. I took the
definitions from Homaei, Shamisa and Garakani: rhyme, جناس and ترصیع from the letters and sounds, تشبیه, کنایه, تلمیح and
the like from the words that give them away. تضاد and مراعات نظیر come from short lists of words (شب and روز, گل and بلبل),
so it misses a pair that isn't listed. ایهام needs the meaning, so I don't look for it. With `saj` below it knows 101
figures, each defined in `data/figures.tsv`.

```python
from ghazal_nlp import figures, saj

for f in figures.find(["سری همچو گنبد تنی همچو کوه", "زمین زیر پایش بُدی در ستوه"]):
    print(f.figure, f.words, f.confidence)
```

`saj.find` does the same for rhymed prose: which clauses answer each other, and whether by rhyme, by measure or both.

```python
[(f.figure, f.words) for f in saj.find("توانگری به هنر است نه به مال و بزرگی به عقل نه به سال.")]
# [('سجع متوازی', ('مال', 'سال'))]
```

It marks about one sentence in five of the Golestān and one in 120 of modern prose, where most are chance rhymes. It
misses a good part too: 14 of 34 on sentences I marked first. Finding nothing doesn't mean nothing is there.

### `verb`: verb analysis and generation

Every reading of a verb token: tense, aspect, mood, person, number, polarity,
participles and perfects. It knows 327 verbs and 124 separable preverb pairs
(بر، در، باز، وا، فرو، سر، فرا، ور، پیش، پس، پا), the copula, and spoken forms (میشه، کنه،
اومدم، نمیدونم، هسم، رفته‌م، رفتش). It abstains on a stem it doesn't know, and on
رفته‌ی: it could be "you've gone", but it's nearly always the ezāfe.
Vowel marks are fine, and have to fit the verb: کُنَم is read, کُردی isn't کردن.
`constructions` reads tenses of two to four words (رفته بود، خواهد رفت، گفته شد،
دارم می‌روم، رفته بوده‌ام، باید گفت، دیده شده بوده است), spoken ones too
(رفته باشه، داشم می‌رفتم), and `conjugate` builds any form.

```python
from ghazal_nlp import verb
[r.features() for r in verb.analyzer().analyze("نمی‌کرده‌ایم").readings]
verb.analyzer().conjugate("برداشتن", mood="imperative", person=2)  # بردار
```

`groups` reads a whole verb group and names its parts: باید رفته باشد، می‌خواهد برود، نباید گفته می‌شد،
شاید بتوان گفت, and a verb with its object pronoun (دیدمش، باید ببینمش). The words have to stand side by side.
A form that is as often a noun (ساختش، بازگشتش) gets no reading.

```python
g, = verb.groups(*map(verb.analyzer().analyze, "باید رفته باشد".split()))
g.lemma, list(zip(g.parts, g.tokens))  # رفتن, [("modal", "باید"), ("verb", "رفته"), ("perfect", "باشد")]
```

Tested on every VERB and AUX word in the UD Persian treebanks:

| | Seraji | PerDT | iPerUDT (informal) |
|---|---:|---:|---:|
| verbs | 17,680 | 72,817 | 8,911 |
| analysed | 97.4% | 97.6% | 89.2% |
| features agree, when analysed | 99.5% | 98.9% | 97.9% |
| features and mood agree, where mood is marked | 98.6% | 90.5% | 95.1% |
| readings per analysed verb | 1.46 | 1.57 | 1.40 |
| می‌ and نمی‌ forms analysed | 99.9% | 99.6% | 99.6% |

Most of what's left are pieces the treebanks split off a word (ست، ند، کن)
and, in iPerUDT, a spoken ه written apart. None of the treebanks marks aspect.
They don't agree with each other on lemmas and some features, so lemmas and
features are scored separately; `verb_eval.py` has the exact rule.

`conjugate` against [UniMorph's Persian paradigms](https://github.com/unimorph/fas),
on five of the tenses it builds (present and past imperfective, simple past, present
subjunctive, imperative). UniMorph writes no ZWNJ, so neither side has one.

| | simple verbs | compound verbs |
|---|---:|---:|
| cells | 1,794 | 5,304 |
| built | 87.6% | 99.0% |
| same form, when built | 95.5% | 98.2% |
| every verb regular (baseline) | 76.6% | 50.0% |

Of the 162 cells that differ, 160 are UniMorph's own garbles (ببرخیز، میبه کار
برند، بافکن) and 2 are بگشا where UniMorph has بگشای. Nine verbs aren't in
my stem list, three of them typos in UniMorph (خندسن، چیندن، رختن).

```sh
ghazal-nlp verb-eval <treebank>/*.conllu
ghazal-nlp conjugate-eval <unimorph>/fas
```

`verb_old` adds the old and poetic forms: بگفت، بیامد، رفتمی، رفتمانی، شنیدستم،
همی‌گوید، می‌برود، بندانی، گفتا، نامدم، مباد, the prohibitive مـ (مپرس), the copula's
short forms (ست، اند), and verbs and preverbs I keep out of the main list
(یارستن، اندرآمد، هاگرفت). Each reading names its rule (`old:be_past` and so on);
`verb:living` marks a verb that's still in use, like قاپیدن. If a form has a reading
today, that comes first and the old one after it: گفتی is "you said", then "he would
say". A rule that fires on a word Moin's dictionary lists as a noun, adjective or
adverb gives nothing (بهشت، مرو): it misses some verbs so as not to read words as verbs.

`verb_old.pair` reads همی، می and نمی written apart from their verb, and adds
`wine_possible` when می could be the wine. `verb_old.constructions` takes the words
as strings and reads the old tenses along with today's: گفته آمد، خواهد کردن، بگرفته بود.

```python
from ghazal_nlp import verb_old
verb_old.analyze("بگفتا").readings[0].lemma  # گفتن
verb_old.pair("همی", "رفت").readings[0].features()
verb_old.constructions("گفته", "آمد")[0].voice  # passive
```

Tested by me on 478 lines from classical poems, tagged by hand. I had seen these lines
when I last changed the rules, so new lines may do worse:

| | |
|---|---:|
| old-form readings with the right verb | 113 of 118 |
| می apart before a verb that doesn't take wine, read as the particle | 27 of 28 |
| other words given a reading, on 250 lines drawn at random | 0 of 1,568 |
| verbs read on those 250 lines, by the analyser alone and with `verb_old` | 233 and 238 of 260 |

And on the forms a history of Persian lists from early prose and verse (also seen
while I wrote the rules):

| | |
|---|---:|
| old verb forms read as the book reads them | 2,410 of 2,939 |
| verbs with a preverb | 97 of 109 |

It is for text full of these forms; on random lines it adds little. Bare imperatives
(کن، باش، گو) stay unread, and so do object pronouns on a verb (دیدمش), which `verb.groups` reads.

### `vowels`: readings and vowel marks

Every reading of a word I could find, from editors' marks (Ganjoor, Wikipedia,
Wikisource, books), dictionaries (Dehkhoda, Steingass, Wiktionary, and Najafi's
dictionary of colloquial Persian) and pronounced sentences (HomoRich's training part),
with counts and sources for each. `choose` picks the
reading a sentence needs; `mark` writes the vowels back, all it is sure of
(`full`) or only those that tell a word from its homographs (`minimal`), keeping
the spelling and spacing. It writes short
vowels, distinguishing sukun, shadda and tanvin, without redundant marks for
long vowels. In verse it can use the metre. Ezāfe is optional (`ezafe=True`).

```python
from ghazal_nlp import vowels
vowels.lookup("گل")           # readings with counts and sources
vowels.choose("گل در باغ رویید.")
vowels.mark("ملک را به ملک بخشید.", mode="minimal")
```

Sources mark one sound in different ways, and different sounds in one way. `vowel_reading` reads a marked
word by its source's habit, and `same` says whether two readings are one: `True`, `False`, or `None` when the
marks leave it open.

```python
from ghazal_nlp import vowel_reading as vr
vr.read("دِین", "steingass").sound, vr.read("دِین", "dehkhoda").sound  # din, deyn
vr.same(vr.read("سَال"), vr.read("سال"))                              # True
```

Tested by me, with the vowels hidden first:

| | words | the commonest reading | `choose` |
|---|---:|---:|---:|
| HomoRich test, fixed homograph set | 66,108 | 61.2% | 95.7% |
| … with no training sentence above 0.5 similarity | 56,914 | 61.2% | 95.5% |
| … with no training sentence above 0.8 similarity | 65,656 | 61.2% | 95.7% |
| SentenceBench, homographs | 164 | 51.2% | 84.1% |
| 122 sentences I labelled, prose and verse | 143 | 51.7% | 76.2% |
| Wikipedia prose dev: every editor's mark recovered | 7,758 | 62.7% | 63.7% |
| Ganjoor, 1,891 dev poems: every editor's mark recovered | 21,885 | 73.8% | 72.9% |
| 150 common homographs in held-out sentences (Wikipedia, blogs, news, poetry) | 297 | 57.9% | 93.6% |

In the last row each sentence was read by two labellers who couldn't see each
other's answers, and the commonest reading leaves out HomoRich's counts, which
are balanced across readings by design.

`minimal` uses 181 reviewed homographs, a second reading with at least 5% of
the lexical or context evidence, and calibrated confidence of 0.8. Function
words ordinarily stay bare. On HomoRich, 96.1% of its marks on labelled
homographs are right, and it marks 38.8% of their occurrences (121,928 located
targets; 7,678 rows have no locatable target). On my labelled set these figures
are 90.2% and 57.3%. Marks elsewhere earn no credit. In prose and poetry I can
score only the slots the editors marked; unmarked slots are unknown. Modern
prose and unfamiliar contexts remain weak, and on Ganjoor the commonest reading
still wins.

### `ezafe`: the ezāfe after a silent ه

`junctions` finds every word from the silent-ه list that's followed by another word,
records how the junction is written (هٔ، ۀ، ه‌ی، هی، ه ی or nothing), and
removes just that mark. Two classifiers then look at the unmarked text:
`written` decides whether a written mark is an ezāfe or an old spelling of ‌ای,
and `junction` decides whether an unmarked junction has an ezāfe. A line break
counts as a boundary.

```python
from ghazal_nlp import ezafe
for j in ezafe.junctions("نامه را نوشتم و خانه زیبا بود"):
    print(j.head, j.mark, j.label, j.reason)
```

`junction` starts with rules for where there's no ezāfe: across punctuation,
before a verb, a copula, a connector or a preposition, before a plural ها or a
می written apart, and after heads that take none (همیشه، چگونه). The rest,
mostly a content word next, go to 150 small boosted trees over corpus counts:
how often the pair turns up, how often writers who mark the ezāfe mark it on
that pair, what usually follows the next word, and the words around. They
trained on 269,349 junctions from the corpus's Starter tables labelled by Hazm's
tagger and 1,257 labelled by hand: 289 by me and 968 by Claude Opus.

`junction` has two profiles. `prose`, the default, is the one above. `verse`
scans the line once with the junction read as an ezāfe and once without, and
takes whichever needs fewer licences. Where the metre says none, or can't
choose, it's none; where it says ezāfe, or there's no metre, the prose trees
decide. Give it the poem's metre when you know it; otherwise it takes the metre
most of the text's hemistichs scan cheapest in, if there are two or more and 40%
of them agree. I give it the whole poem.

```python
ezafe.junctions("فرستاده شاه را پیش خواند", profile="verse",
                metre="فعولن فعولن فعولن فعل (متقارب مثمن محذوف یا وزن شاهنامه)")
```

I check it on labelled sites and on SentenceBench and HomoRich pronunciations:

| | sites | agree | always the commoner label |
|---|---:|---:|---:|
| `written`, dev | 92 | 91 (99%) | 89.1% |
| `written`, first test | 61 | 57 (93.4%) | 85.2% |
| `written`, second test | 48 | 46 (95.8%) | 95.8% |
| `written`, SentenceBench | 14 | 13 (93%) | 100% |
| `written`, HomoRich | 2,747 | 98.5% | 98.9% |
| `junction`, prose, 5 folds | 524 | 480 (91.6%) | 66.8% |
| `junction`, prose, random sample, 5 folds | 149 | 137 (91.9%) | 73.2% |
| `junction`, prose, held-out text | 300 | 89.6% | 69.4% |
| `junction`, verse | 252 | 238 (94.4%) | 91.3% |
| `junction`, SentenceBench | 132 | 117 (89%) | 76.5% |
| `junction`, HomoRich | 59,080 | 90.5% | 73.5% |

The `written` dev sites (`data/ezafe-written-dev.jsonl`) were labelled while I
wrote the rules, and I changed the rules after looking at the first test
(`data/ezafe-lab-1.jsonl`), so only the second is clean. `written` beats always
saying ezāfe on the first and ties on the second.

Every hand label I had for `junction` when I trained it is in its training, so
those rows are cross-validated: the trees are retrained five times, each time
without a fifth of the documents, and scored on that fifth. The held-out row is
300 unmarked junctions from text I set aside before building any of this, labelled
like `heh`'s test below and weighted back to that text. The 524 are my prose
labels, many picked where the old rules were unsure; 149 of them are a random
sample of unmarked junctions from the Starter tables. I set the verse rule on the
252 Ganjoor junctions, so that row isn't a clean test. HomoRich's ezāfe marks were
added automatically (a POS tagger and a dictionary, per its paper), and about 40%
of its sentences GPT-4o wrote, so its rows measure agreement with that tagging,
not with people.

`sites()` only sees words on its list, which on samples from seven tables is
54–67% of the ه-final words that aren't verbs.

```sh
ghazal-nlp ezafe --profile verse --metre "<Ganjoor's label>" < poem.txt
ghazal-nlp ezafe-eval
ghazal-nlp g2p-eval test_set.csv
```

### `ezafe.heh`: the ezāfe written as ه

Informal writing often makes the ezāfe visible with ه: دیواره اتاقه من for
دیوارِ اتاقِ من. `heh` takes every word ending in ه before another word, leaves
out verbs and Arabic, and says whether the ه is that ezāfe (`wrong`, with the
pair rewritten with a kasra) or belongs there (`right`: خونه، خوبه، پسره رفت).

It's 700 boosted trees over corpus counts of the two words (how edited text
spells the word, how often the pair is written bare or with a kasra, what
follows each) and the words around, trained on kasras rewritten as ه. Another 300
trees, trained on 13,234 labelled sites, correct them; they also see how
informal the 40 characters on either side read (`informality`). The labels are
mine (992) and Claude's.

It flags a site at probability 0.9; `threshold` changes that. I tested it on
text I set aside before building any of it: 1,431 sites from 110,770 in 70,087
documents of spoken text, blogs, web, news, books and verse, drawn across the
range of scores and weighted back. Claude Opus and Claude Fable labelled them
blind, and I labelled every site either tool flags, every one they disagreed on
and a sample of the rest, where their labels held.

| | precision | 95% interval | share of the errors flagged |
|---|---:|---:|---:|
| threshold 0.9 | 0.97 | 0.94–1.00 | 0.19 |
| threshold 0.8 | 0.94 | 0.90–0.97 | 0.27 |
| the opt-in model below, 0.9 | 0.97 | 0.94–0.99 | 0.46 |
| the opt-in model below, 0.8 | 0.95 | 0.92–0.97 | 0.54 |
| 0.5.0 | 0.80 | 0.72–0.88 | 0.23 |

About one ه in 200 there is this ezāfe. The first two rows are this
release; the model's rows were measured on 0.6.0.
It still misses plenty, including the first example above.

```sh
ghazal-nlp ezafe-heh "اسمه من علیه"
```

### `neural`: the opt-in model

One TookaBERT fine-tuned for both decisions: first on 1,050,349 sites (kasras
rewritten as ه, and junctions labelled by Hazm's tagger), then on the hand
labels. For `heh`, trees over the same features correct its scores. It needs
torch and transformers (`pip install ghazal-nlp[neural]`) and the model's folder,
which I'll publish after a legal review.

```python
from ghazal_nlp.neural import Ezafe
model = Ezafe("path/to/model")
model.junctions("نامه را نوشتم و خانه زیبا بود")
model.heh("دیواره اتاقه من", threshold=0.9)
```

`junctions` keeps the rules and puts the model where the trees would decide. On
the held-out text it's right on 96.2% (94–98%) of the unmarked junctions, the
trees on 89.6% (86–93%); under five folds on the hand labels the two were level,
90.5% and 93.3% against 91.6% and 91.9%. On the ezāfe written as ه it finds two
and a half times as many at the same precision (table above).

### The Tajik Shāhnāme as gold

Tajik Cyrillic writes the short vowels and the ezāfe. I aligned a Tajik copy of
the Shāhnāme to Ganjoor's, hemistich by hemistich, and put its vowels on the
Persian letters. `data/shahnameh-tajik-test.jsonl` holds 3,000 hemistichs from
the held-out fifth of the poems, each word with its vocalized form and whether
an ezāfe follows; only words the alignment accounted for letter by letter are
kept.

| | words / sites | tool | baseline |
|---|---:|---:|---:|
| `vowels`, one reading: it fits | 2,772 | 84.2% | |
| `vowels`, several: the commonest fits | 12,123 | 77.0% | a random one 47.1% |
| `vowels`, several: one of them fits | 12,123 | 97.6% | |
| `ezafe.junction`, prose | 561 | 71.3% | always none 90.6% |
| `ezafe.junction`, verse, the metre given | 561 | 96.8% | always none 90.6% |
| `ezafe.written`, marked sites | 51 | 96.1% | always ezāfe 96.1% |

The vowels are the Tajik edition's (یَکی، سَر، و read u), and Tajik doesn't
tell i from ī or u from ū. The prose profile fails on the verse: a silent-ه
head before a noun with no ezāfe is the usual case there (همه کوه، تیره خاک),
and it finds one at 155 of 508 such junctions. I tuned the verse profile on the
other four fifths of the poems (11,417 sites), where it gets 97.1% against 90.5%
for always none. In this metre an ezāfe after a silent ه is always long, so the
verse profile doesn't count lengthening it as a licence.

The 252 Ganjoor junctions above, the whole poem given as the text:

| | sites | agree | always none |
|---|---:|---:|---:|
| classical sources | 58 | 56 (96.6%) | 91.4% |
| modern verse | 194 | 182 (93.8%) | 91.2% |

On modern verse it finds 10 of the 17 real ezāfes and adds 5 that aren't there.
Nimaic verse keeps a foot but not a line length, so some poems agree on the wrong
classical metre, and there the trees decide.

```sh
ghazal-nlp shahnameh-eval
```

### `orthography`: spelling rules

Two styles: `ghazal`, my house spelling, and `academy`, the Academy's دستور خطّ
فارسی with a page for each rule. A finding is a `violation` (no careful writer
does it: Arabic ي, a space before ها, می written apart), `house` (both are
fine, here's mine) or `advisory` (a likely error I'm less sure of, shown only
with `min_confidence="low"`). Every rule is a TOML record in `rules/` with the
registers it applies to and examples it must and must not flag; a case it
can't decide is left alone.

```python
from ghazal_nlp import orthography
for f in orthography.rulebase("ghazal").check("آنها کتاب ها را میخوانند").findings:
    print(f.rule_id, f.severity, f.text, "→", f.suggestion)
orthography.is_silent_he("خانه"), orthography.is_silent_he("راه")  # True, False
```

Where the two styles differ:

| | `academy` | `ghazal` |
|---|---|---|
| ezāfe after silent ه | خانهٔ / خانۀ; خانه‌ی is wrong | خانه‌ی; خانهٔ and خانۀ are fine |
| plural and comparative | ZWNJ, joined allowed | ZWNJ (house); joined is fine |
| compounds (پایان‌نامه، بین‌المللی) | its printed lists | two-part joins where careful writers mostly join them (house); three parts stay apart |
| tanvin (واقعاً) | required | left as written |
| preferred spellings (اطاق/اتاق) | the Academy's pick | both fine |
| می before a verb | ZWNJ; spaced form only | ZWNJ; spaced or joined, checked by `verb` |
| two words run together (خواهندکرد) | not covered | `advisory` |
| digits, «», …, Latin , ; ? | not covered | Persian digits, « », …, ، ؛ ؟ |

Arabic and names keep their ة; ة written for the ezāfe becomes ه‌ی (توسعة
اقتصادی → توسعه‌ی اقتصادی).

Tested by me on 386 findings from fresh text (news, Wikipedia, social media,
books, blogs), judged blind before seeing the suggestion and weighted to how
often each finding occurs. A finding counts only if my correction is exactly
its suggestion: `violation` 97.6%, `house` 92.8%, `advisory` 56% (19 findings).

On [PerSpellData](https://github.com/rominaoji/PerSpellData)'s word-boundary
pairs, `exact` needs the same separator as the correct side, `apart` only that
the letters are kept apart (PerSpellData often has a space where I write ZWNJ):

| `ghazal` | precision, exact / apart | recall, exact / apart |
|---|---:|---:|
| Virastman, 95,353 pairs | 21.0% / 73.8% | 3.7% / 4.7% |
| … with advisories | 37.4% / 77.8% | 8.6% / 9.6% |
| the rest, 56,916 pairs | 47.0% / 77.4% | 9.4% / 9.5% |

```sh
ghazal-nlp check "آنها کتاب ها را میخوانند"
ghazal-nlp check --style academy --min-confidence low "..."
ghazal-nlp rules [--style academy]
ghazal-nlp verify
ghazal-nlp orthography-eval wrong_virastman.txt correct_virastman.txt
```

### `arabic`: Arabic inside Persian

Finds Arabic inside Persian text: a probability for every word, and spans of
Arabic syntax two words or longer (a Quran verse, a hadith, an Arabic
hemistich, a formula like علیه السلام, a set phrase like فی الحال, a title).
A loanword in Persian syntax is Persian however Arabic it looks (علم، ثلث،
مع‌الوصف). Standard library only.

```python
from ghazal_nlp import arabic

arabic.spans("او گفت: «هذا هو الذی لم یکن له شریک» و رفت.")
arabic.mask("علم و ثلث را به کار برد", strict=True)  # all False
```

`strict=True` is for a normalizer: a higher threshold, and the old rules have
to agree. `quran=QuranIndex(paths)` adds exact Quran wording from a local
Tanzil copy, which doesn't ship. `detector()` and the CLI are the old rules.

Tested by me on 275 lines from six kinds of text (classical prose, verse, wiki,
news, web, social), held out from everything the model was built on, and
weighted to how often each kind of line occurs:

| | word precision | word recall | lines with Arabic found | false alarms per 1,000 lines |
|---|---:|---:|---:|---:|
| rules (0.6.0) | 82% | 39% | 59% | 0.07 |
| model | 85% | 63% | 72% | 0.66 |
| strict, with the Quran index | 86% | 45% | 62% | 0.07 |

```sh
ghazal-nlp arabic "چنانکه گفته‌اند الحمد لله رب العالمین و ..."
```

### `language`: Arabic and Turkish lines in Persian verse

Persian poets wrote Arabic and Turkish too, whole poems and single hemistichs
inside Persian ones, and the scanner reads every line as Persian. `language`
says which of the three a line is in. It's a note beside the scan and stops
nothing: the line is scanned either way. Turkish means Turkish in Persian
script, Azerbaijani or Ottoman. Standard library only.

```python
from ghazal_nlp import language

language.line("الا یا ایها الساقی ادر کأسا و ناولها")  # 'ar'
language.poem(lines)  # 'fa', 'ar' or 'tr' for each line of one poem
```

`poem` reads a poem's lines together: where at least half of four lines or
more are Arabic, or Turkish, a line the letters leave open goes with them.
`ghazal-nlp scan` prints the note under a line that isn't Persian; its JSON
and the `scan_verse` tool carry it for every line.

It's a naive Bayes model over groups of up to five letters. Tested by me, once,
on poems it hadn't seen: Ganjoor's Arabic, Turkish and mixed (ملمع) collections
and six kinds of Persian text, verse and prose. A collection isn't one language
(a Persian divan holds Arabic hemistichs, an Arabic section holds Persian
poems), so I read every line it called otherwise than its collection and scored
against the reading:

| of 100 lines | read alone | read in its poem |
|---|---:|---:|
| Arabic lines missed (1,663 lines) | 1.8 | 0.8 |
| Turkish lines missed (562) | 2.8 | 1.1 |
| lines of mixed poems called wrong (149) | 1.3 | 1.3 |
| Persian lines called Arabic or Turkish (4,524) | 0.6 | 0.6 |

Persian is worst in Baba Taher's dialect, 1.5 in 100 (its دیرم and دیره look
like Turkish دیر); the other five kinds stay between 0 and 0.8.

### `normalize`: the Ghazal Corpus normalizer

The normalizer behind the `normalized` column of the Ghazal Corpus, version
1.0.0, so other text can be put in the same form. It repairs what isn't a
choice and leaves the rest as written: Arabic letters and presentation forms,
invisible characters and ZWNJs that change nothing, Arabic-Indic digits,
spacing and punctuation, ة in Persian words, and the junctions careful writers
write with a ZWNJ (می before a verb, ها, an ending after ه, compounds they
mostly join). Code in ``` blocks or `backticks` stays as written. A poem keeps
ای apart after a word, since it's mostly the vocative.

This is a copy of 1.0.0. The corpus normalizer keeps changing; this one only
changes with a release here. It gives the same bytes as the corpus normalizer
on 10,917,739 rows of the corpus bench, every source and profile.

```python
from ghazal_nlp import normalize
normalize.normalize("كتاب ها را ميخوانم.")           # کتاب‌ها را می‌خوانم.
normalize.normalize("پندم مده ای دوست", verse=True)  # پندم مده ای دوست
normalize.house("آنها 20% بیشتر")                    # آن‌ها ۲۰٪ بیشتر: my house forms where Persian has two right ones
normalize.key("خانهٔ پدری")                          # خانه پدری: every surface difference folded, for search and duplicates
normalize.equivalent("خانهٔ پدری", "خانه‌ی پدری")      # True: equal up to accepted variants
normalize.profile("ckb", "document")                 # "arab": the steps a corpus row in that language got (PROFILES)
```

### `tokenizer`: subword tokens

A Unigram tokenizer with 32,000 entries. It's lossless: the 256 bytes are in
the vocabulary, so any text encodes and decodes back exactly. Every digit is a
token of its own. IDs 0–63 are controls (`<unk>`, `<s>`, `</s>`, `<pad>`, then
slots for chat, audio, images and later use). It needs the Hugging Face
tokenizers library (`pip install ghazal-nlp[tokenizer]`).

```python
from ghazal_nlp.tokenizer import Tokenizer
tok = Tokenizer()
ids = tok.encode("می‌خواهم به خانه‌ی دوستم بروم.")
tok.decode(ids)                                      # the same text
tok.count("می‌خواهم به خانه‌ی دوستم بروم.")           # 6
```

I picked the settings with small language models trained on the same text
with different tokenizers, measuring bits per byte on held-out Persian.
Unigram read it 1.5% better than BPE (four seeds each). 32k was the best size
from 16k to 300k, though 24k and 40k were within noise. At 85M parameters 32k still
beat 64k by 1.7% and 150k by 5.3%. This file is the same recipe trained on
text whose vocabulary I can publish. On Persian it uses 0.2% fewer tokens than
the one I measured.

On held-out text:

| | tokens per word | words split |
|---|---|---|
| formal Persian | 1.15 | 11% |
| informal Persian | 1.23 | 15% |
| verse | 1.20 | 16% |
| English | 1.35 | 21% |
| Arabic | 2.17 | 64% |
| code | 1.74 | 35% |

## Data

The code is MIT. The data in `ghazal_nlp/data` is CC BY 4.0, except the files
that quote Wikipedia, Wikisource or Ganjoor, which are CC BY-SA 4.0 (`data/LICENSE`
lists them); each TSV's header says where it comes from. `ezafe-junction-counts.tsv.gz`
and `ezafe-junction-trees.json` are `junction`'s counts and trees. `data/normalize` holds
the normalizer's tables as the corpus has them, counted on the corpus.
`tokenizer.json` is the tokenizer; `data/LICENSE` says what it was learned from.
`language-ngrams.tsv.gz` is `language`'s table of letter groups; `data/LICENSE` says the same for it.
`aruz-model.tsv.gz` is `aruz_model`'s table of counts.
`aruz-rare.tsv` is `aruz_rare`'s list of patterns, each with where it is known from.
The Arabic model also derives statistics and parameters from Ganjoor and the
sources listed in its provenance; it is CC BY-SA 4.0.
The vowel tables and models are also CC BY-SA 4.0; HomoRich's recommended
training split supplies word pronunciations and context labels. The treebanks,
SentenceBench, UniMorph, PerSpellData and
Ganjoor-Rhythm-Bench are only read for testing and aren't included.

`data/corpus-sample.jsonl.gz` is the Ghazal Corpus 1.0.0 Sample, 500 documents
(50 from each Starter table) with `text` and `normalized`, to try the tools on;
each row carries its own licence (`data/LICENSE`):

```python
import gzip, json
from importlib.resources import files
rows = [json.loads(line) for line in gzip.open(files("ghazal_nlp") / "data/corpus-sample.jsonl.gz")]
```

The test data, one item per line (my labels, except the last). Each quoted row
names its page (`title`, `url`); the authors of a Wikipedia or Wikisource page
are in that page's history:

- `ezafe-written-dev.jsonl`, `ezafe-junctions-dev.jsonl` and `ezafe-lab-1.jsonl`:
  silent-ه junctions. The text around the junction with its mark removed
  (`neutralized_text`, `neutral_head_span`, `neutral_next_span`), the mark
  that was there (`observed_mark_class`), `blind` (my label without seeing the
  mark) and, in the dev files, `revised` (my final label).
- `arabic-spans-lab.jsonl`: a span the detector found, and whether it's
  Arabic (`arabic`, `boundary` when the edges are off, `not_arabic`).
- `arabic-lines-lab.jsonl`: whether a line holds Arabic of two words or more.
- `shahnameh-tajik-test.jsonl`: Shāhnāme hemistichs with each word's vowels and
  ezāfe from the Tajik copy (ArabovMK/shahnameh-tajik-corpus, CC BY-SA 4.0).

## References

What the tools are built from and tested on:

- Ganjoor: [ganjoor.net](https://ganjoor.net), its [API](https://api.ganjoor.net) and [source](https://github.com/ganjoor). The poems, the editors' marks and the metre labels behind `aruz`, `vowels` and `ezafe`.
- Finn Thiesen, *A Manual of Classical Persian Prosody, with Chapters on Urdu, Karakhanidic and Ottoman Prosody*. Wiesbaden: Harrassowitz, 1982. ISBN 3-447-02104-7. The source of `readings-thiesen.tsv`, and of the است contraction, the robāʿī family and the دوری caesura in `aruz`.
- پرویز ناتل خانلری، ابوالحسن نجفی، امید طبیب‌زاده و ابوالحسنی، in their books on Persian metres, and the metres of سیمین بهبهانی's and نیما's poems: with Ganjoor and Thiesen, where the patterns in `aruz-rare.tsv` are known from.
- امید طبیب‌زاده (به کوشش)، *وزن شعر فارسی از دیروز تا امروز* (مجموعهٔ سخنرانی‌های نخستین هم‌اندیشی وزن شعر فارسی و اشعار ایرانی در انجمن زبان‌شناسی ایران، ۹ و ۱۰ اردیبهشت ۱۳۸۹). تهران: فرهنگستان زبان و ادب فارسی، نشر آثار، ۱۳۹۰. ISBN 978-600-6143-12-5. Najafi's «دایره‌ای با ۱۸۰ وزن» (one metre is what can co-occur in one poem; the دوری halves), Shamisa on ابدال in the first foot, and Samiʿi Gilani's table of Saʿdī's metres, used to check Ganjoor's labels.
- John Mace, *Persian Grammar: For Reference and Revision*. London: RoutledgeCurzon, 2003. Appendix I, the irregular present stems behind `verb-stems.tsv`.
- فرهنگستان زبان و ادب فارسی، *دستور خطّ فارسی*، ویراست جدید، ۱۴۰۱ ([PDF](https://apll.ir/wp-content/uploads/2023/07/Dastour-e-Khat-17.04.1402.pdf)). The `academy` rules, the silent-ه spellings (pp. 46–47) and the stem changes after ب، ن and می (pp. 38–39).
- پرویز ناتل خانلری، *تاریخ زبان فارسی*، ج ۲ و ۳. Old verb forms, and the verbs and preverbs in `verb-old-stems.tsv` and `verb-old-preverbs.tsv`.
- علی‌اشرف صادقی، *مسائل تاریخی زبان فارسی* و *تکوین زبان فارسی*. More old verb forms, and four verbs of today in `verb-stems.tsv`.
- [لغت‌نامهٔ دهخدا](https://dehkhoda.ut.ac.ir), for doubtful verbs (اندودن، فراختن).
- ابوالحسن نجفی، *فرهنگ فارسی عامیانه*. تهران: نیلوفر، ۱۳۸۷. How spoken words are said, in `vowels`.
- [UD Persian Seraji](https://github.com/UniversalDependencies/UD_Persian-Seraji): Mojgan Seraji, Filip Ginter and Joakim Nivre, [Universal Dependencies for Persian](https://aclanthology.org/L16-1374/), LREC 2016.
- [UD Persian PerDT](https://github.com/UniversalDependencies/UD_Persian-PerDT): Mohammad Sadegh Rasooli et al., [The Persian Dependency Treebank Made Universal](https://arxiv.org/abs/2009.10205), 2020.
- [iPerUDT](https://github.com/royakabiri/iPerUDT): Roya Kabiri, Simin Karimi and Mihai Surdeanu, [Informal Persian Universal Dependency Treebank](https://aclanthology.org/2022.lrec-1.766/), LREC 2022.
- Charles Elkan and Keith Noto, [Learning Classifiers from Only Positive and Unlabeled Data](https://cseweb.ucsd.edu/~elkan/posonly.pdf), KDD 2008. The learned ezāfe classifier on the `dev` branch.

- L. P. Elwell-Sutton, *The Persian Metres*. Cambridge University Press, 1976.
- Aso Mahmudi and Hadi Veisi, [Automatic Meter Classification of Kurdish Poems](https://arxiv.org/abs/2102.12109), 2021: the same design as `aruz` (enumerate weight readings, score over the poem), for Kurdish.
- [Ganjoor-Rhythm-Bench](https://huggingface.co/datasets/farbodbij/Ganjoor-Rhythm-Bench), and Theodore S. Beers's [sangin](https://github.com/theodore-s-beers/sangin), the XLM-R metre classifier.
- Mahta Fetrat Qharabagh, Zahra Dehghanian and Hamid R. Rabiee, [Fast, Not Fancy: Rethinking G2P with Rich Data and Rule-Based Models](https://arxiv.org/abs/2505.12973), 2025 (HomoRich), and [LLM-Powered Grapheme-to-Phoneme Conversion: Benchmark and Case Study](https://huggingface.co/datasets/MahtaFetrat/SentenceBench), ICASSP 2025 (SentenceBench).
- [UniMorph](https://unimorph.github.io/), Persian paradigms from Wiktionary.
- Romina Oji, Nasrin Taghizadeh and Heshaam Faili, [PerSpellData](https://aclanthology.org/2021.nsurl-1.2), NSURL 2021.

Other Persian tools and data I found useful:

- [Hazm](https://github.com/roshan-research/hazm), [Parsivar](https://github.com/ICTRC/Parsivar), [DadmaTools](https://github.com/Dadmatech/DadmaTools) and [Stanza](https://github.com/stanfordnlp/stanza): normalisation, tokenisation, tagging and parsing.
- [Perstem](https://github.com/jonsafari/perstem) and [Persian-Morphology](https://github.com/omidrohanian/Persian-Morphology): a stemmer and a two-level morphology in foma.
- [PARSEME shared task data](https://gitlab.com/parseme/sharedtask-data), including Persian multiword expressions.
- [ParsMap](https://huggingface.co/datasets/sbunlp/ParsMap): formal and informal Persian pairs.
- [farhangestan](https://github.com/5j9/farhangestan): the Academy's approved terms as data.
- [Shekar](https://github.com/amirivojdan/shekar): an Academy-guided normaliser and spell checker, the closest toolkit to this one.
- Pegah Nourian et al., [On the Importance of Ezafe Construction in Persian Parsing](https://aclanthology.org/P15-2144/), ACL 2015, an ezāfe layer on the dependency treebank; and Ehsan Doostmohammadi et al., [Persian Ezafe Recognition Using Transformers and Its Role in Part-Of-Speech Tagging](https://arxiv.org/abs/2009.09474), 2020.
- [GE2PE](https://github.com/Sharif-SLPL/GE2PE) and [HomoRich](https://huggingface.co/datasets/MahtaFetrat/HomoRich-G2P-Persian): Persian G2P with ezāfe and homograph sets.
- [PerLex](https://aclanthology.org/L10-1486/), a morphological lexicon, and [PersPred](https://aclanthology.org/W13-1002/), light-verb constructions.
