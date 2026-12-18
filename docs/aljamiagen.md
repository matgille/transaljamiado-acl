# `aljamiagen`: the rule table, the augmentation and the rule-based baseline

> Method documentation of the stand-alone package in `src/aljamiagen/` (this file was the README of the `aljamiagen` repository;
> the models, data and tables of the paper are described in the top-level [README](../README.md)).

Latin transliteration ⇄ aljamiado (Spanish written in Arabic script), from a human-written rule table.
Pure Python ≥ 3.10, standard library only.

```python
from aljamiagen import latin_to_abjad, arabic_to_latin

latin_to_abjad("ḏe ser una")                      # 'ذَا شَارْ اُنَ'
latin_to_abjad("pra", sample=True, seed=1)        # weighted random variant, reproducible
arabic_to_latin("ذَا شَارْ اُنَ")                    # 'ḏe ser una'
```

```
python3 -m aljamiagen cer                         # CER of both directions on the dev data
python3 -m aljamiagen speed [--lines]             # time line by line + Latin -> Arabic -> Latin loss
python3 -m unittest discover -s tests             # the whole test suite
```

## Layout

| Path | Role |
|---|---|
| `src/aljamiagen/rules.py` | Reads and validates the TSV rule table (`RuleSet`, `Group`, `Option`) |
| `src/aljamiagen/transliterate.py` | `latin_to_abjad(latin)` |
| `src/aljamiagen/normalize.py` | Unicode forms (Latin NFKC, Arabic NFD) and input cleaning (case, `*`, digits, unknown accents), notes and signs of the speed text |
| `src/aljamiagen/metrics.py` | Levenshtein, CER with and without diacritics |
| `src/aljamiagen/augment/` | Options of the Latin → Arabic direction, off by default: scribal letters, Arabic passages, `make_pair` (see *Augmentation*) |
| `src/aljamiagen/baselines/rulebase.py` | `arabic_to_latin(arabic)`, rule-based baseline |
| `src/aljamiagen/baselines/lmstudio.py` | LLM baselines through LM Studio (`zero`, `correct`, `fix`), `cer` and `speed` commands, scoring of cached runs |
| `src/aljamiagen/baselines/cache/claude_agent_zero.tsv` | Cached zero-shot answers of a Claude agent on the 39 dev lines (`line`, `latin`) |
| `src/aljamiagen/dev.py` | Dev data reader, CER report, speed test |
| `src/aljamiagen/__main__.py` | `python -m aljamiagen cer` and `speed` |
| `src/aljamiagen/data/latin_to_aljamia_v2.tsv` | The human rule table (v2) |
| `tests/data/speed_sample.txt` | A 15th-century Spanish text with its editorial markup (source of the speed text) |
| `tests/data/speed.txt` | The speed text: 83 lines, notes, numerals and signs removed (`normalize.remove_notes`, `strip_symbols`) |
| `tests/data/dev_csic_53_obf.tsv` | Dev data: 39 manuscript lines (`image line source target`) |

## Method

**Unicode forms: Latin is NFKC, Arabic is NFD.** Latin is precomposed (`ḏ` is one character), which is how the
rule table is written. NFKC rather than NFC so that compatibility characters of old editions (ſ, ﬁ, ª, º,
full-width letters) read as the letters they stand for; the table and the dev data contain none, so there it
equals NFC. Arabic is decomposed (harakat, shadda, sukūn separate and in canonical order; ؤ = و + hamza).
Only Arabic runs are decomposed, so mixed strings keep both forms. Table cells, dev data, inputs and outputs
all follow this (`src/aljamiagen/normalize.py`); the CER compares in NFD internally.

### Latin → Arabic script (`latin_to_abjad`)

The rules are data, not code: one TSV row is one rewrite option (`Abjad`, `Probs`, `Regexp`, `ordre`).

1. **Load** (`rules.load_rules`, cached). Rows are sorted by `ordre` (unique, 1–325). Rows sharing one
   regexp, even when not adjacent, become the alternatives of one `Group` placed at their first row
   (325 rows → 234 groups). The loader refuses duplicate `ordre`, uncompilable regexps and
   probabilities that do not sum to 1.
2. **Clean** each line: lower-case, drop silent characters (`*` `-` brackets, digits), fold accented
   letters the table does not mention (ā → a), keep the ones it does (ḏ ç ṣ ṭ ī ū …), then NFKC.
3. **Pipeline**: apply every group in order as one `re.sub` on the evolving text. Later rules read the
   Arabic already produced (193 regexps look behind at harakat), and some rules rewrite Latin to Latin
   (`qv` → `qu`). No padding is added to the line, as in the upstream generator.
4. **Choose** an option per match: the most probable one (deterministic, default) or a weighted draw
   (`sample=True`, `seed=` for reproducibility).

### Arabic script → Latin (`baselines.rulebase.arabic_to_latin`)

A deterministic reader over *units* (base character + its combining marks):

- Consonants come from the table's context-free one-letter rows (`rulebase.letter_table`; when several
  rows write one letter, the alphabetically first Latin letter wins: ش→s, ب→b, ك→c).
- Vowel marks give `a` / `o` / `i`; a bare seat after the mark extends it: `َا`→e, `ِي`→ī, `ُو`→ū, `َى`→á.
- Shadda: `بّ`→p, `شّ`→x, `جّ`→ch, `رّ`→rr, other letters are doubled.
- Glides after a vowel (`ِيَا` = ie, `ُوَا` = ue); `ك` before e/i = qu; consonant + `ر` clusters
  (`كَار`+`َا` = cre, `غَرَ` = gra); silent unmarked final `ه`; lone `اِ` = y; `شُ`/`شُشْ` = su/sus;
  `َا` after emphatics (ص ض ط ظ ح خ ع) = ā.
- Developed by repeated measurement: compute the CER, list the most frequent character confusions
  (Levenshtein alignment), fix the biggest, re-measure. Lines 1–29 were used for this, lines 30–39
  held out.

### Metric

CER = Levenshtein distance / reference length, micro-averaged over lines. Strings are put in NFD
and spaces ignored, because the manuscript runs words together. "Without diacritics" removes all
combining marks (Arabic harakat, shadda, sukūn; Latin macrons, dots, cedillas). The Latin reference is
lower-cased and loses its editorial `*`.

## Results (39 dev lines)

| Direction | With diacritics | Without |
|---|---|---|
| `latin_to_abjad` (table not tuned on this data) | 0.063 | 0.067 |
| `arabic_to_latin`, all lines | 0.077 | 0.067 |
| `arabic_to_latin`, lines 1–29 (tuning) | 0.076 | 0.066 |
| `arabic_to_latin`, lines 30–39 (held out) | 0.083 | 0.070 |

`arabic_to_latin` iteration: 0.352 (letter lookup) → 0.154 (vowel seats, shadda) → 0.102 (glides,
clusters, ā/á) → 0.077.

## LLM baselines (`python -m aljamiagen.baselines.lmstudio`)

Same 39 dev lines, one call per line, scored like `arabic_to_latin` (CER against the lower-cased Latin, spaces
ignored). Model: `unsloth/qwen4-35b-a3b` in LM Studio, temperature 0, **thinking off** (`reasoning: "off"` on the
native `/api/v1/chat` endpoint; with thinking on a line needs minutes and LM Studio ran out of context). Single runs,
and runs at temperature 0 still differ: two `zero` runs gave 0.710 and 0.732, so differences below about 0.02 are noise.

| System | What the model sees | With diacritics | Without |
|---|---|---|---|
| `arabic_to_latin` (rule-based) | | 0.077 | 0.067 |
| LM Studio `zero` | the Arabic, the letter table and the reading rules | 0.732 | 0.685 |
| LM Studio `correct` | the Arabic and the rule-based draft | 0.234 | 0.193 |
| LM Studio `fix` | only the draft and a list of its usual defects | 0.425 | 0.395 |
| Claude agent, zero-shot (cached) | the same prompt as `zero`, the 39 lines in one conversation, no tools | 0.109 | 0.096 |

None of them beats the rule-based reader. The prompts say the text is Spanish of about the 15th to 17th century and
must not be modernised, and still the Qwen4 outputs often modernise or paraphrase (`mortezina podentinosa` became
`marquesa poderosa`), drop the dotted letters the reference keeps, or romanise like Arabic (`ʾiš`). `correct` and `fix` are
worse than the draft they start from: in a first `fix` run, 38 of the 39 replies scored worse than the draft. Keeping the draft
when the reply differs from it by more than a threshold (`--max-edit`) only limits the damage (0.082 at 5% on an
earlier run, never below 0.077), and keeping only o/u, b/v, c/ç, i/y swaps and added spaces gave 0.076. The agent is
the closest (0.109) with the same rules and no draft. It is a cache: `python -m aljamiagen.baselines.lmstudio cer
--from-file aljamiagen/baselines/cache/claude_agent_zero.tsv` rescored it without calling anything; the model is the
session's default Claude model, and the lines were answered in one conversation, not one call each.

## Speed (`python -m aljamiagen speed`)

`tests/data/speed.txt` is `speed_sample.txt` cleaned for the benchmark:

- every editorial note is dropped with its words: rubrics `{RUB. …}`, signatures `{SG. …}`, Latin quotations
  `{LAT. …}`, markers `{IN2.}` / `{CB1.`, folio marks `[fol. 2v]` (`normalize.remove_notes`);
- every sign is dropped: markup `<n>`, brackets, `¶`, `&`, punctuation, numerals; the letters inside editorial
  brackets stay (`a(m)[t]ojos` → `amtojos`);
- a word split by a hyphen at the end of a line is joined (`demasia-` / `do` → `demasiado`).

Only letters, spaces and line breaks remain: 83 texts (one text = one line), 3,897 Latin characters →
5,310 Arabic characters. Timing is line by line: one call per line after a warm-up pass, single core
(`--lines` prints the time of every line).

| | per text, mean | median | p95 | max | throughput |
|---|---|---|---|---|---|
| `latin_to_abjad` | 0.19 ms | 0.16 ms | 0.50 ms | 0.75 ms | ≈ 240,000 chars/s |
| `arabic_to_latin` | 0.02 ms | 0.02 ms | 0.06 ms | 0.10 ms | ≈ 2,800,000 chars/s |

The whole file, line by line, takes 16 ms Latin → Arabic and 2 ms Arabic → Latin. Time grows with line length: the
slowest lines are the longest joined ones (220 chars: 0.75 ms; 47 chars: 0.16 ms), about 3.4 µs per character.
Cold start (import + rule table + first call): about 26 ms + 2 ms. The forward direction is 234 regex
substitutions per text, hence ~9× slower than the single-pass reverse reader.

**LLM baselines** (`python -m aljamiagen.baselines.lmstudio speed --mode ...`), the same 83 texts, one call per text,
sequential, Qwen4 in LM Studio on a local machine with nothing else running, thinking off, no warm-up pass
(a first measurement made while another job used the same server was 15 to 20% slower):

| | per text, mean | median | p95 | max | whole file | tokens per text |
|---|---|---|---|---|---|---|
| `zero` | 4.2 s | 4.3 s | 8.5 s | 12.0 s | 352 s | 18 |
| `correct` | 5.3 s | 4.8 s | 8.6 s | 11.7 s | 436 s | 15 |
| `fix` | 2.4 s | 1.8 s | 7.0 s | 12.2 s | 201 s | 14 |

That is about 15, 12 and 26 Arabic characters per second, against 2,800,000 for `arabic_to_latin` (five orders of
magnitude). The first call of each run took 12 s. The time is almost all generation and prompt
processing, so it follows the output length. With thinking on (the model default) the three lines tried took about 7 minutes each and all
reached the 4,000-token limit without an answer. The Claude agent answered the 39 dev lines in about
two minutes in one conversation (about 3 s per line), which is not comparable: no per-line calls, different hardware.

**Round trip Latin → Arabic → Latin** (against the line as the pipeline reads it: lower-cased, NFKC, accents
the table does not know folded): CER **0.081** with diacritics, **0.072** without. The loss comes from what
the script cannot keep. Of the 267 edits, 83
are `o`/`u` (the same damma writes both), 32 `c`/`ç` (ce/ci and ç are both س), 24 `v`/`b`, 16 an extra `r`
(initial `r` is written like `rr`), 23 `y`/`i` and 5 `g`/`j`.

## Augmentation: what it adds to the baseline (`src/aljamiagen/augment/`)

The baseline pair is `(clean_latin(latin), latin_to_abjad(latin))`; with every option off `make_pair(latin)` returns exactly that (tested on the 83 speed lines).
The table already converts every scribal letter (`ḏ`→ذ, `ṭ`→ط, `qü`→ڧُو ...) but plain Spanish never contains them, and the table never writes Arabic. The options
add those to the **Latin target**, then the unchanged table converts. Rates come from the Transalja 2.2 generator (`enrichir_latin`, `inserer_arabe`), are
in one `RATES` dict per module, and are documented in `data/enrichissement_latin.tsv`. Everything is off by default and seeded (`seed` = int or `random.Random`).

| Option | What it adds | Rates | Code |
|---|---|---|---|
| `enrich=True` | scribal letters in the Latin: ḏ ḍ ṭ (from d, t), ḥ ḫ (from h), ʿa, q / qü (from c), ī ō ū (stressed vowels); copula *e* → *y* | drawn **per line** from a scribe profile: ḏ 80 % of the d for a "ذ" scribe (1 line in 4), 5 % otherwise; ḥ 30 %, ḫ 22 %; q 5–15 %; ʿa 5–10 % (+10 % in hiatus); ī 25 % stressed / 2 % else; ō ū 15 % stressed for 1 scribe in 5 | `enrich.py` |
| `arabize=True` | letters that exist only in Arabic: ṣ ṯ ẓ | s 1 %, t 2 % (not before r), z 10 % | `enrich.py` |
| `arabic=True` | Arabic passages from `data/lexique_arabe.tsv` (179 terms) and `formules_arabes.tsv` (20 formulas): the validated abjad in the abjad, `*transliteration*` in the Latin | *dios*→Allah 30 % (+ eulogy 50 %); *mahoma*→Muḥammad always (+ eulogy 80 %); eulogy after a prophet 15 %; isolated term 10 %; opening formula 5 % | `passages.py` |
| `bare_arabic=P` | share of lines whose Arabic passages have **no vowels** (bare abjad + consonantal transliteration: `الله` / `'Llh`, `محمد` / `Mḥmd`), using only variants that exist in the lexicon | default 0.1 | `passages.py` |

Vowels in the Arabic, checked on the dev lines: **0 of 190** Arabic words of 3+ letters are bare (all carry harakat, in the 10 lines with `*…*` too, and their
transliterations are vowelled: `yaçtakirūna`); in the lexicon 168 of 179 entries are vocalised (≈ 91 % of the occurrences). Hence the default 0.1; `bare_arabic=1.0`
gives the mostly-bare variant. (`tests/test_augment.py` pins the dev check.)

```
python3 -m aljamiagen augment --enrich --arabic --arabize --seed 3 --show 13     # baseline vs augmented, line by line, then letter counts
python3 -m aljamiagen augment --enrich --arabic --noise                          # then through noise.noisify (glued words, harakat drop, spaces)
python3 -m aljamiagen.generate --tei PATH/TO/TEI --enrich --arabic --bare-arabic 0.1 --seed 0      # the corpus generator (needs the TEI edition, not shipped)
python3 -m aljamiagen.augment.build dev.tsv dev_aug.tsv --seed 1 --enrich --arabic --arabize   # a set from the Latin of a transaljam TSV
```

Examples (`--seed 3`, speed text):

```
line 7   baseline   latin in sisto remando los puertos seguros
                    abjad اِنْ شِشْتُ رَّامَنْدُ لُشْ بُّوَارْتُشْ شَاغُرُشْ
         augmented  latin in sisṭo remando los puertos *naḥues* seguros
                    abjad اِنْ شِشْطُ رَّامَنْدُ لُشْ بُّوَارْتُشْ نَحُوَاشْ شَاغُرُشْ
line 13  baseline   latin buscad bien el fin de aquestos que escriuo
         augmented  latin buscaḏ bien el fin ḏe aquestos que escriuo        (ذ in the abjad: بُشْكَذْ ... ذَا)
```

Counts over the 83 speed lines (`--enrich --arabic --arabize --seed 3`): baseline 0 of every special letter and 0 passages; augmented ḏ 39, ḍ 9, ṭ 4, ṣ 11, ẓ 1, ṯ 2, ḥ 20, ḫ 1, ʿ 12, ī 27, ō 8, ū 2, q 10, 13 Arabic passages.

Notes. `noise.noisify` (glued words, 6 % harakat drop, space jitter) is reused as is and works downstream: `noisify(latin_target, lambda _: abjad, seed=rng)`. It returns `None` when Latin
and abjad do not align word by word, which `generate.py` skips; over 20 seeds × 83 lines that is 4.1 % of the lines at baseline, 5.1 % with `enrich`, 6.7 % with `enrich`+`arabic`.
Not ported from the Transalja generator: its historical-spelling pre-processing (`ramistes`, numerals, graphies) and the open points of its README (silent final ه, ِيَّ, سّ,
hyphenated line ends).

## Ablation sets: the augmentation knob by knob (`python -m aljamiagen.augment.ablation`)

For an ablation study (which part of the augmentation does the work?) every feature is a **knob** that can be on or off. `python -m aljamiagen.augment.ablation list`
prints them; the knobs belong to the groups of the table below, and the groups are what the two series switch.

| group | knobs | what it writes |
|---|---|---|
| `dental` | dental | ḏ ḍ ṭ (the scribe's ذ) |
| `length` | length | ī ō ū |
| `ayn` | ayn | ʿa |
| `ha` | ha | ḥ ḫ |
| `arabize` | arabize | ṣ ṯ ẓ |
| `qaf` | qaf | q, qü |
| `copula` | copula | the copula e written y |
| `passages` | allah, muhammad, prophets, terms, formulas | Arabic passages between `*...*`: dios→Allah, Mahoma→Muḥammad, eulogies, an isolated term, an opening formula |
| `bare` | bare | 10 % of the excerpts write their passages without vowels |
| `glue`, `harakat`, `spacing` | the same | the noise of `noisify`: glued function words (90 %), 6 % of the vowel marks dropped, random spaces (4 % added, 7 % removed) |

* **`add`**: the cumulative series. `add-00-baseline` is the plain pipeline (with the noise), then one group more at each step, in the order of their frequency in the
  ground truth (ḏ ḍ ṭ 591, ī ō ū 184, ʿ 158, ḥ ḫ 110, ṣ ṯ ẓ 84; the passages are 38 % of its characters), up to `add-09-bare` = the whole augmentation.
* **`drop`**: leave one out. The whole augmentation with one group switched off: `drop-dental` ... `drop-bare`, and `drop-glue`, `drop-harakat`, `drop-spacing` for the noise.

```bash
python3 -m aljamiagen.augment.ablation build --source data/synthetic --out data/ablation --series all --jobs 8     # 22 sets, ~5 minutes
python3 -m aljamiagen.augment.ablation build --source data/synthetic --out data/ablation --name mine --on dental,length,allah,glue
python3 -m aljamiagen.augment.ablation stats data/ablation --out results/tables/ablation_sets.tsv                  # letters per set
```

Each set is a folder `data/ablation/<name>/{train,dev,test}.tsv` (the format of `data/augmented`, so `--train data/ablation/add-03-ayn/train.tsv --dev .../dev.tsv`
trains any model on it) with a `manifest.json` (knobs, seed, counts). `data/ablation/` is **not tracked** (about 25 MB a set); the command rebuilds it identically
from the shipped data, and `results/tables/ablation_sets.tsv` records the letters of every set.

How the sets are made:
* The **source** is the Latin of `data/synthetic` (the sentences before any noise: 99,000 / 1,000 / 1,000), not the TEI edition, which is not shipped. The
  full set is therefore *not* the shipped `data/augmented` (another draw, other lines dropped) but is built by the same code with the same rates; **compare the
  ablation rows to `add-09-bare`, not to the paper's augmented row**.
* Switching a knob off sets its rates to 0 and the draws are still made, and every line has **its own random streams** (passages, letters, arabisation, noise; derived
  from the seed, the split and the line number). So two sets that differ by a knob of the letters, of the arabisation or of the noise differ *only* by it, line by
  line (same scribe, same draws; tested). The passages change the text before the letters are drawn: with and without them the sets are alike in distribution,
  not line by line.
* The train, dev and test splits use three seeds (`--seed`, +1, +2); the default `--seed 1` is the one of the shipped table.

## Known limits

- **Dev data is tiny** (one manuscript, 39 lines, about 2,400 characters), so differences below
  ~0.01 are noise. Line 20 is a bad pair (`u 25` ↔ `25`) and always scores 1.0.
- **Lexical choices are not rules**: o/u, b/v, ḏ/d, long ā. They cost most of the remaining
  `arabic_to_latin` error.
- **Word joining is not modelled**: the manuscript writes about 1.7 Latin words per Arabic word;
  `latin_to_abjad` keeps the spaces.
- **Table shadowing**: the `ei` rules (rows 250–259) never fire at word end because row 177
  (`i(?=\s|$)`) runs first.
- `latin_to_abjad` output is a function of the Latin: it has no scribal variation beyond the
  probabilities in the table.
