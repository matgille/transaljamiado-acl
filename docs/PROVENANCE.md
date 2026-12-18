# Provenance

The original code is by Matthias Gille Levenson and Thibault Clérice. This repository was rebuilt, and the code reorganised,
by Claude (Anthropic) in an agentic coding session (Claude Code), from the authors' working repositories. Nothing in the originals was modified.

## Sources

| Part | Source |
|---|---|
| `src/aljamiagen/`, `tests/` (rule table, augmentation, rule-based reader, LLM baselines) | `aljamiagen`, branch `augmentation`, commit `e4efffa`, plus the three baselines that were untracked there (`claude_cli.py`, `lmstudio_batch.py`, `mistral.py`) |
| `src/transaljam/metrics.py`, `seq2seq.py`, `tracker.py`, `code_switching.py` | `transaljam-scripts` `origin/main` (`6675c25`) overlaid with the authors' uncommitted work of the local branch `look-at-training-branch` (`cer_metric.py`, `train_ByT5.py`, `test_byT5.py`, `test_mT5.py`, `track_cer.py`) |
| `src/transaljam/rnn/` | the uncommitted `rnn_model.py`, `train_RNN.py`, `test_RNN.py` |
| `src/transaljam/score.py`, `arabic_report.py` | the scoring scripts of the working session, merged (`arabic_report.py` of `transaljam-scripts`) |
| `data/synthetic`, `data/augmented` | `transaljam-scripts` `origin/main` `data/` (sha256 identical to the files the models were trained on) |
| `data/ground_truth/ood_test.tsv` | the final 823-line out-of-domain set (the `corpus_OOD.tsv` of `origin/main` is an older, 273-line version) |
| `results/hypotheses`, `results/llm_cache_*` | outputs of the final runs of every system |

## What was changed

* **BLT removed.** The BLT adapter, its training and test scripts, and its rows in the tables are not part of this repository.
* **Merged scripts.** `train_{ByT5,mT5}{,_correct}.py` and `test_{byT5,mT5}.py` became `transaljam seq2seq {train,test}` with
  `--model byt5|mt5` and `--draft` (dual input). Adapters trained by the old scripts still load.
* **Training reads the TSVs.** The old scripts read tokenised caches (`enc_ara_*.pt`); these were checked to contain exactly the
  rows of the TSVs, in the same order, so inputs are unchanged.
* **Metric.** `cer_metric.py` is `transaljam/metrics.py`; "with diacritics" is now an option (`marks_kept()`) instead of a monkey-patch.
* **Tables.** `python -m transaljam score` reproduces the 52 non-BLT rows of the final table exactly.
* **Purged rows.** They remove the letter ه only (as `rnn-test --purge`), not the marks after it (as
  `aljamiagen.baselines.lora.purge`).
* **Paths.** Hard-coded paths were replaced by options (`generate.py --tei`, `seq2seq --base`, ...).
* **Licences.** MIT for code and CC BY-NC-SA 4.0 for data, chosen by the authors.

## Checked

* The unit tests pass, with and without torch.
* The scoring reproduces every number of the final tables.
* Regenerating the hypotheses with the merged `seq2seq test` from the existing adapters gave identical files for ByT5 dual
  input (augmented) and mT5 (augmented). For ByT5 augmented, 5 of 823 lines differ (CER 6.52 % against 6.57 % shipped) and the
  purged variant gives 7.24 % against 7.45 % shipped (these two figures are in the scoring of the paper, before the line-end hyphens were left out) (201 lines differ; how the shipped purged file was produced could not be
  recovered exactly). The shipped hypotheses are the reference of the tables.
* Smoke trainings of the merged CLIs (ByT5, dual mT5, byte RNN single and dual) run end to end and their models test.

## Added after the rebuild

Version 1.1.0 (see `CHANGELOG.md`): the models on the Hub (three repositories), `transaljam transliterate` (inference API and CLI),
`transaljam quantization` (CER, size, GPU and CPU speed), `transaljam letter-cost`. These are new code, written by Claude in the same
session, and are not in the authors' original repositories.

## Not done

* No full retraining was run. GPU training is not bit-reproducible; see `experiments/README.md`.
* The venue of `CITATION.cff` is TODO. The weights were uploaded (public, one repository per family with a sub-folder per variant) to `ponteineptique` on the Hub, from the adapters of the paper: ByT5 original = `byT5_base`, augmented = `byT5_aug`; the others from the `transfer-*` folders and `RNN_*`.
