# Ground truth

## `ood_test.tsv` — the out-of-domain test set (823 lines)

Header row, then one manuscript line per row, four tab-separated columns:

| Column | Content |
|---|---|
| `abjad` | the line in Arabic script (vocalised) |
| `latin` | the line as edited in Latin script (old Spanish spelling, no modernisation); Arabic passages are written in a scholarly transliteration **between asterisks** (`*Muḥammad*`) |
| `break` | `no` on 159 lines, empty on 664 (annotation inherited from the editors' export; TODO(authors): document its meaning) |
| `doc` | the document/page the line comes from: 32 groups (BNE Mss, CUL, FDHCA…) |

* 332 lines contain at least one starred Arabic passage (4,222 scored characters inside the passages).
* The metric ignores case, diacritics, spaces and apostrophes. In the paper's table the starred passages are **scored**
  (the asterisks are dropped on both sides); `transaljam.metrics.corpus_cer` masks them, as the dev metric during training does.
* The letter ه is 6 times more frequent here than in the synthetic data; the `purged` rows of the results table score systems run
  on a source without it (`--purge ه`).
* No line (Arabic or Latin side) occurs in any file of `../synthetic` or `../augmented` (checked by `tests/test_data_files.py`).

## `dev_manuscript.tsv` — 39 manuscript lines (`abjad<TAB>latin`, no header)

One manuscript, used as a small real-data dev set, reported at each epoch next to the synthetic dev (never used to select a
checkpoint), and as the 39 examples in the prompt of the Claude, Mistral and Qwen baselines. Disjoint from `ood_test.tsv`.
