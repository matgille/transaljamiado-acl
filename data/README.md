# Data

Every file is tab-separated, UTF-8, **without a header** (except `ground_truth/ood_test.tsv`), one pair per line:
`source` = the Arabic-script line (the *abjad*), `target` = the Latin edition line.
The checksums are in `SHA256SUMS` (`make check-data`); the tests also check sizes and that the ground truth is never trained on.

| Folder | Files | Lines | What |
|---|---|---|---|
| `synthetic/` | `train`, `dev`, `test` | 98,999 · 1,000 · 1,000 | Pairs generated from Latin editions of Castilian texts by the rule table (`aljamiagen`, Latin → abjad) plus scribal noise (`aljamiagen.noise`). The original (non-augmented) training data. |
| `augmented/` | `train`, `dev`, `test` | 93,529 · 951 · 939 | The same kind of pairs generated with the augmentation (`aljamiagen.augment`: scribal letters ḏ ṭ ḥ…, Arabic passages between `*…*`). The augmented training data. |
| `ground_truth/` | `ood_test.tsv` | 823 | Real manuscript lines with their Latin edition. **The test set of the paper.** Never trained on. |
| | `dev_manuscript.tsv` | 39 | Real manuscript lines used as a second dev set and as the examples of the prompted baselines. Never trained on. |

Details of the ground truth: [`ground_truth/README.md`](ground_truth/README.md).

## Things worth knowing

* **Not replicable from scratch.** The synthetic sets were generated from a TEI edition of the Castilian texts that is *not* shipped
  (`python -m aljamiagen.generate --tei DIR` needs it). The shipped TSVs are the files the models were trained on; they are the
  reference. `python -m aljamiagen.augment.build` regenerates an augmented set from the Latin column of any TSV, but the seeds of the
  shipped files are not recorded, so a regenerated set is equivalent in kind, not byte-identical.
* **One unusable row.** `synthetic/train.tsv` has 99,000 lines; line 16,373 has an empty source (`\t 1540`) and is skipped by
  `transaljam.data.read_tsv`, hence 98,999 training pairs. The file is kept as trained on, so that its checksum is the paper's.
* **The synthetic dev sets are easy.** The synthetic `dev.tsv` shares 134 Latin lines with `synthetic/train.tsv` (no Latin line is
  shared between train and test). Dev CER of the synthetic sets is therefore optimistic and only selects checkpoints; the paper's
  numbers are on `ground_truth/ood_test.tsv`.
* **Licence.** CC BY-NC-SA 4.0 (see `../LICENSE-DATA`). The authors are responsible for the rights on the manuscript transcriptions.
