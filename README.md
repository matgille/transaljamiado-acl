# Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents

Code, data, hypotheses and tables of the paper by Matthias Gille Levenson, Olivier Brisville-Fertin and Thibault Clérice.
The task: read Spanish written in Arabic script (*aljamiado*) and write it in the Latin transliteration used by editors
(`ḏe ser una mortezina`), on real manuscript lines the models never saw.

> **How this repository was made.** The code is by **Matthias Gille Levenson** and **Thibault Clérice**, the original coders
> (`transaljam-scripts` and `aljamiagen`). This clean-up and final repository was rebuilt by Claude (Anthropic) in an agentic
> coding session (Claude Code): the code was reorganised by Claude from the authors' working repositories; the research, the data and the
> results are the authors'. The numbers of the paper were re-computed from the shipped hypotheses and match; see
> [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for what came from where and what was changed.

## Quickstart (no GPU, no dependency, about a minute)

```bash
git clone https://github.com/matgille/transaljamiado-acl.git && cd transaljamiado-acl
pip install -e .                  # Python >= 3.10, standard library only
make test                         # unit tests
make tables                       # recomputes every table of the paper from results/hypotheses/
make check-data                   # the data files are the ones of the paper (sha256)
python -m transaljam score        # the main table on the screen
```

Training and testing the neural models needs a GPU and `pip install -e ".[ml]"` (see [Replicate the models](#replicate-the-models)).

## Results

Out-of-domain test: 823 real manuscript lines (`data/ground_truth/ood_test.tsv`). Error rates in %, lower is better; case, spaces,
apostrophes and (for CER and WER) diacritics are ignored, as are the hyphens at the end of a line; the starred Arabic passages are scored. Full table with and without
diacritics, with the purged variants, and the Arabic-passages report: [`results/tables/`](results/tables).

| System | Training data | CER | WER |
|---|---|---|---|
| Rulebase (no learning) | | 8.5 | 81.7 |
| ByT5 | original | 11.7 | 49.0 |
| ByT5 | augmented | 6.1 | 37.7 |
| ByT5, dual input (Arabic + rulebase) | augmented | 5.1 | 37.7 |
| mT5 | augmented | 15.9 | 48.9 |
| mT5, dual input | augmented | 13.1 | 51.7 |
| Byte RNN (25.8 M parameters) | original | 11.8 | 49.8 |
| Byte RNN | augmented | 5.7 | 37.1 |
| Byte RNN, dual input | augmented | **4.7** | **34.6** |
| Claude Opus 5.5, 39 examples in the prompt | none | 5.0 | **18.9** |
| Mistral Large 3, same prompt | none | 38.8 | 86.3 |
| Qwen4 35B-A3B (local), same prompt | none | 51.5 | 86.7 |

## Repository map

```
data/                    the data (CC BY-NC-SA 4.0)            -> data/README.md
  synthetic/             train/dev/test: pairs generated from Latin editions by the rule table (original training data)
  augmented/             train/dev/test: the same with the augmentation (scribal letters, Arabic passages)
  ground_truth/          ood_test.tsv (823 manuscript lines, the test set), dev_manuscript.tsv (39 lines)
results/
  hypotheses/            one TSV per system: its output for the 823 lines of the test set
  llm_cache_*/           the raw replies of Claude, Mistral and Qwen (so that they are replayed, never re-queried)
  systems.tsv            which hypotheses file is which row of the table
  quantization/          hypotheses of the quantised models (fp32 / int8 / nf4)
  tables/                the tables of the paper (`make tables`), quantization.tsv, cpu_speed.tsv, letter_cost.tsv
experiments/             one script per model family: the exact commands and hyper-parameters   -> experiments/README.md
src/aljamiagen/          the rule table Latin <-> Arabic script, noise, augmentation, rule-based reader, LLM prompts (standard library only)
src/transaljam/          scoring (metrics.py, score.py, arabic_report.py), ByT5/mT5 (seq2seq.py), byte RNN (rnn/),
                         inference API + CLI (annotate.py), quantization.py, letter_cost.py, tracker, CLI
tests/                   unit tests (python -m unittest discover -s tests)
scripts/hf_models.py     upload / download the trained models on the Hugging Face Hub
docs/                    PROVENANCE.md, aljamiagen.md (how the rule table and the augmentation work), CHANGELOG.md
```

One command line serves everything: `python -m transaljam {score, arabic-report, letter-cost, variance, transliterate, quantization, seq2seq, rnn-train, rnn-test, track, code-switching}`.

## Transliterate your own text

```python
from transaljam.annotate import Transliterator
model = Transliterator.from_pretrained("byt5-augmented-dual")        # any name of src/transaljam/models.tsv, or a local path
model.transliterate(["اَشْذَاشَارْاُنَ مُرْتَازِنَ"])                       # -> ['as ḏe ser una mortezina']
```

```bash
python -m transaljam transliterate --model rnn-augmented-dual --input lines.txt --out annotated.tsv     # TSV: line + TAB + Latin
python -m transaljam transliterate --model byt5-augmented-dual --text "اُنَ" --format latin
python -m transaljam transliterate --model byt5-augmented-dual --precision nf4 --input corpus.tsv --column 2 --header
```

The model is downloaded from the Hub the first time (`pip install -e ".[ml]"`). Dual input (the rule-based draft as second source)
is detected from the model, you do not set it. `--format` is `tsv` (default, the input line and the Latin), `latin` or `jsonl`;
`--precision` is `fp32` (default), `bf16`, `fp16`, `int8`, and for ByT5/mT5 `bnb-int8` and `nf4`.

## Quantization

CER of the two dual-input models at lower precision, same 823 test lines and beam 5 (`python -m transaljam quantization`,
[`results/tables/quantization.tsv`](results/tables/quantization.tsv)); size = weights with the adapter merged.

| Model | Precision | CER % | WER % | Size (MB) |
|---|---|---|---|---|
| ByT5 dual | fp32 | 5.07 | 37.7 | 1,199 |
| ByT5 dual | int8, bitsandbytes (GPU) | 5.03 | 37.5 | 556 |
| ByT5 dual | nf4, bitsandbytes (GPU) | 5.08 | 37.2 | 449 |
| ByT5 dual | int8, dynamic PyTorch (CPU) | 10.5 | 54.5 | 302 |
| Byte RNN dual | fp32 | 4.72 | 34.6 | 103 |
| Byte RNN dual | int8, dynamic PyTorch (CPU) | 4.68 | 34.6 | 27 |

The byte RNN loses nothing at int8 and is 4 times smaller. ByT5 keeps its accuracy with the bitsandbytes int8 and nf4 (nf4 halves the
size less than 4-bit would suggest: the embeddings and the LoRA stay in 16 bits), but the plain dynamic int8 of PyTorch doubles its
CER. Seconds are in the table but only compare within a device (the dynamic int8 runs on the CPU). `pip install -e ".[quant]"` for
bitsandbytes; `bash experiments/06_quantization.sh` reruns the study (about 10 minutes).

### Speed on the CPU

Measured on an AMD Ryzen 7 5800X (8 cores, 16 threads), no GPU, beam 5 (`python -m transaljam quantization --cpu-speed`,
[`results/tables/cpu_speed.tsv`](results/tables/cpu_speed.tsv)). *Throughput*: 16 threads, batches of 16, the 823 test lines.
*Latency*: one thread, one line at a time, the first 50 lines (its CER is on those 50 lines only).

| Model | Precision | Size (MB) | CER % (823 lines) | Throughput (lines/s) | Latency (ms/line) |
|---|---|---|---|---|---|
| Byte RNN dual | fp32 | 103 | 4.72 | 3.2 | 370 |
| Byte RNN dual | int8 | 27 | 4.68 | 4.5 | 179 |
| ByT5 dual | fp32 | 1,199 | 5.07 | 1.1 | 2,451 |
| ByT5 dual | int8, PyTorch dynamic | 302 | 10.5 | 1.6 | 734 |
| ByT5 dual | int8, bitsandbytes | 556 | 5.03 | 0.95 | 2,986 |
| ByT5 dual | nf4, bitsandbytes | 449 | 5.08 | 0.64 | 8,935 |

The byte RNN at int8 is the practical CPU choice: same CER, about 14 times faster than ByT5 per line on one thread, 27 MB. ByT5's
PyTorch int8 is 3 times faster per line on one thread but at twice the error. bitsandbytes also runs on the CPU and keeps the CER, but it
is slower than fp32 there (it dequantises at every matrix product): use it to save memory on a GPU, not to speed up a CPU. The RNN does not gain from more threads (its beam search is
bound by the step-by-step Python loop, not by the matrix products), ByT5 does.

## What a wrong letter costs

One wrong character is worth 100 / 30,082 = 0.0033 CER points (30,082 scored reference characters). `python -m transaljam letter-cost`
splits the CER by letter ([`results/tables/letter_cost.tsv`](results/tables/letter_cost.tsv), every system, with and without
diacritics): a letter's *cost* is the points of CER it causes when substituted or deleted, and the insertions are a row of their own.
The costs add up to the CER (tested). The hyphens at the end of a line (158 in the test set: a word broken over two lines) are not scored, in the
reference or in the output; they used to cost every system but Claude 0.5 points of CER. The largest costs, for the dual ByT5 (CER 5.07):

| Letter | Count | Errors | Error rate % | Cost (CER points) | Main error |
|---|---|---|---|---|---|
| inserted letters | | 487 | | 1.62 | a, s, i |
| u | 1,399 | 229 | 16.4 | 0.76 | written o (186) |
| a | 4,212 | 106 | 2.5 | 0.35 | deleted |
| v | 211 | 102 | 48.3 | 0.34 | written b (92) |
| e, y, i, o, b | | 60 to 91 each | 2.4 to 11.6 | 0.20 to 0.30 | e/a, i/y, o/u, b/v |

Three things make up more than half of the edits: spurious letters (32 %), `u` written `o` (15 %) and `v` written `b` (7 %). The rulebase
pays the same `u`/`o` and `v`/`b` confusions much more (u: 45 % wrong, 2.08 points; v: 100 % wrong), which is what the neural models learn. With
diacritics counted, the wrong marks cost only 0.3 points more.

## Replicate

**The tables (no GPU).** `make tables` recomputes `results/tables/*` from `results/hypotheses/*`; `make check-tables` fails if they
differ from the shipped ones. CI does both on every push.

**The hypotheses of the LLM baselines (no GPU, no API key).** `bash experiments/01_baselines.sh` replays the cached replies.

**The models (GPU, 24 GB).** `pip install -e ".[ml]"`, then `bash experiments/02_byt5.sh`, `03_mt5.sh`, `04_rnn.sh` (hours; times
and hyper-parameters in [`experiments/README.md`](experiments/README.md)). Training is seeded but not bit-reproducible on GPU: expect
a few tenths of a point of CER. To re-run a *test* only, download the models (below) and run `python -m transaljam seq2seq test
--adapter models/byt5-augmented`. Regenerating the hypotheses from the original adapters gave identical files for two models and
files within 0.2 points of CER for two others (a few lines differ with the GPU and the decoding batch); the shipped hypotheses are
the reference of the tables.

**The data.** The shipped TSVs are the training data of the paper. The TEI edition they were generated from is not shipped; see
[`data/README.md`](data/README.md) for what can and cannot be regenerated.

## Pretrained models

The weights are not in git. They are on the Hugging Face Hub, public, one repository per model family with one sub-folder per
variant (`original` / `augmented` training data, `-dual` = Arabic + rulebase draft as input); CC BY-NC-SA 4.0.

| Repository | Variants | System ids |
|---|---|---|
| [`ponteineptique/transaljamiado-byt5`](https://huggingface.co/ponteineptique/transaljamiado-byt5) | ByT5-small + LoRA | `byt5_original`, `byt5_augmented`, `byt5_dual_original`, `byt5_dual_augmented` |
| [`ponteineptique/transaljamiado-mt5`](https://huggingface.co/ponteineptique/transaljamiado-mt5) | mT5-small + LoRA | `mt5_original`, `mt5_augmented`, `mt5_dual_original`, `mt5_dual_augmented` |
| [`ponteineptique/transaljamiado-rnn`](https://huggingface.co/ponteineptique/transaljamiado-rnn) | byte RNN (`best.pt`, `average.pt`) | `rnn_original_best`, `rnn_augmented_best`, `rnn_dual_original`, `rnn_dual_augmented` |

```bash
pip install -e ".[ml,hub]"
python scripts/hf_models.py download --org ponteineptique --only byt5-augmented-dual      # -> models/byt5-augmented-dual
python -m transaljam seq2seq test --adapter models/byt5-augmented-dual --out results/hypotheses/byt5_dual_augmented.tsv
python -m transaljam rnn-test --dual --weights models/rnn-augmented-dual/best.pt          # the RNN variants
```

The local names (`byt5-augmented-dual`, ...) are those of `src/transaljam/models.tsv`; `scripts/hf_models.py upload` is the script that
published them.

## Citation

See [`CITATION.cff`](CITATION.cff). The venue is still to be filled in by the authors.

```bibtex
@inproceedings{gillelevenson2026aljamiado,
  title     = {Automatic Transliteration of {Aljamiado} ({Spanish} {Ajami}) Historical Documents},
  author    = {Gille Levenson, Matthias and Brisville-Fertin, Olivier and Cl{\'e}rice, Thibault},
  year      = {2026},
  note      = {Code and data: https://github.com/matgille/transaljamiado-acl}
}
```

## Licences

Code: MIT ([`LICENSE`](LICENSE)). Data (`data/`, `results/`): CC BY-NC-SA 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
The models on the Hub are released under CC BY-NC-SA 4.0 as well.
