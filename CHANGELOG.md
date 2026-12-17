# Changelog

## 1.1.0
- Models published on the Hugging Face Hub: `ponteineptique/transaljamiado-{byt5,mt5,rnn}`, one sub-folder per variant
  (`original`, `augmented`, `original-dual`, `augmented-dual`); `scripts/hf_models.py` uploads and downloads them.
- `python -m transaljam transliterate` and `transaljam.annotate.Transliterator`: transliterate new text with any model (dual input
  detected), at fp32, bf16, fp16, int8, bnb-int8 or nf4.
- `python -m transaljam quantization`: CER, size and speed of the dual ByT5 and the dual byte RNN at lower precision, on the GPU and
  on the CPU (`results/tables/quantization.tsv`, `cpu_speed.tsv`).
- `python -m transaljam letter-cost`: the share of every letter in the CER (`results/tables/letter_cost.tsv`).
- Data licence changed to CC BY-NC-SA 4.0.
- Fix: a generated newline could split a hypothesis over two TSV lines; model outputs are now written on one line.

## 1.0.0
- First release: data, rule table, augmentation, ByT5 / mT5 / byte RNN training and testing, LLM baselines, scoring of every table of the
  paper from the shipped hypotheses, unit tests and CI. Rebuilt by Claude Code from `aljamiagen` and `transaljam-scripts`.
