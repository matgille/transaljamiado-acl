# Experiments: from a paper row to the command that made it

Run from the repository root, in this order. Scripts 01 and 05 need no GPU; 02–04 need one CUDA GPU (24 GB) and `pip install -e ".[ml]"`.

| Script | Produces | Time (RTX 3090) |
|---|---|---|
| `01_baselines.sh` | Claude, Mistral, Qwen hypotheses (replay of the shipped caches) | seconds |
| `02_byt5.sh` | ByT5: original, augmented, and the two dual-input models | 5 h (original), 1.5 h (augmented), 1.5 h each (dual) |
| `03_mt5.sh` | mT5: original, augmented, plain and dual input | 25 min each |
| `04_rnn.sh` | byte RNN: original / augmented, single / dual input | about 70 min each |
| `05_tables.sh` | `results/tables/*` from `results/hypotheses/*` | seconds |
| `06_quantization.sh` | CER, size and speed (GPU, then CPU) at fp32 / int8 / nf4 of the two dual-input models | 10 min + 2 h on the CPU |
| `07_letter_cost.sh` | what a wrong letter costs in CER, from the hypotheses (no GPU) | seconds |
| `08_ablation_data.sh` | the 22 data sets of the ablation of the augmentation (`data/ablation/`, not tracked; no GPU) | minutes |

The models land in `models/` (git-ignored) and the hypotheses in `results/hypotheses/`, where `make tables` scores them.
Seeds are fixed (`--seed 42` for ByT5/mT5, `--seed 0` for the RNN), but GPU training is not bit-reproducible: expect a few tenths of a
point of CER between runs, and use the shipped hypotheses to reproduce the paper's tables exactly.

## Paper row → system id → command

| Row of the results table | System id (`results/systems.tsv`) | Where |
|---|---|---|
| Rulebase | `rulebase` | computed by `transaljam score` |
| ByT5 base / ByT5 augmented | `byt5_original`, `byt5_augmented` | `02_byt5.sh` |
| ByT5 dual input: Arabic + rulebase; ByT5 original data, dual input | `byt5_dual_augmented`, `byt5_dual_original` | `02_byt5.sh` |
| mT5 augmented / original / dual input | `mt5_augmented`, `mt5_original`, `mt5_dual_*` | `03_mt5.sh` |
| RNN; RNN original data; (avg last 5) | `rnn_augmented_best`, `rnn_original_best`, `rnn_*_avg` | `04_rnn.sh` |
| RNN dual: Arabic + rulebase; RNN original data, dual input | `rnn_dual_augmented`, `rnn_dual_original` | `04_rnn.sh` |
| Claude Opus 5.5 / Mistral Large 3 / Qwen4 35B-A3B | `claude_opus_5_5`, `mistral_large_3`, `qwen4_35b_a3b` | `01_baselines.sh` |

## What differs between the models (read from the training logs and adapter configs)

| | LoRA rank (α = 2r) | LoRA dropout | Batch | Source limit |
|---|---|---|---|---|
| ByT5, plain | 256 | 0 | 16 × 8 | 511 bytes |
| ByT5, dual input | 64 | 0.1 | 64 × 2 | 1,024 bytes |
| mT5, plain and dual | 64 | 0.1 | 128 × 1 | 511 / 1,024 tokens |

All: 10 epochs, learning rate 1e-4, 200 warm-up steps then cosine decay to 10 %, weight decay 0.01, bf16, checkpoint with the lowest
dev CER, greedy dev decoding and beam 5 at test time, target limit 511.
RNN: single input batch 96, lr 2e-3, 2,000 warm-up steps; dual input batch 48, lr 1.4e-3, 4,000 warm-up steps.

## Variance over seeds

The paper reports one run per model. To measure the spread, train each model with other seeds (the same hyper-parameters, `--seed 1`, `--seed 2`)
and report `python -m transaljam variance --runs DIR`, where `DIR` holds `<system id>__seed<k>.tsv` hypotheses; the paper's run counts as the first
seed (42 for ByT5 / mT5, 0 for the byte RNN) and the standard deviation appears from three runs. A Slurm job array for the 12 models x 2 seeds
(24 tasks, one GPU each) is not tracked here because it holds the accounts and paths of one cluster; it only calls the commands of
`02_byt5.sh`, `03_mt5.sh` and `04_rnn.sh` with `--seed`.

## Notes

* `mt5-synthetic` reported a dev CER above 1 at epoch 1 (the model had not started to emit text); it ends at 6.0 %. Read the last
  epoch, not the first.
* The purged rows score hypotheses made on a source without the letter ه (`--purge ه`: the letter only, not the marks after it).
* `seq2seq test` reads `task.json` of the adapter to know whether it expects the draft. Adapters trained before that key existed
  (the ones of the paper) are recognised by "correct" in the directory name; pass nothing else.
