#!/usr/bin/env bash
# mT5-small + LoRA, four models (about 25 min each): original / augmented data, plain / dual input.
# LoRA rank 64 (alpha 128, dropout 0.1), batch 128 without accumulation, 10 epochs.
source "$(dirname "$0")/common.sh"
BASE="${MT5_BASE:-google/mt5-small}"       # a local copy works offline

for kind in synthetic:mt5-original augmented:mt5-augmented; do
  d=${kind%%:*}; n=${kind#*:}
  $PY -m transaljam seq2seq train --model mt5 --base $BASE --epochs 10 --lr 1e-4 --warmup 200 --rank 64 --dropout 0.1 \
      --batch-size 128 --accum 1 --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n
  $PY -m transaljam seq2seq train --model mt5 --base $BASE --draft --epochs 10 --lr 1e-4 --warmup 200 --rank 64 --dropout 0.1 \
      --batch-size 128 --accum 1 --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n-dual
done

$PY -m transaljam seq2seq test --adapter $MODELS/mt5-original      --base $BASE --out $HYPS/mt5_original.tsv
$PY -m transaljam seq2seq test --adapter $MODELS/mt5-augmented     --base $BASE --out $HYPS/mt5_augmented.tsv
$PY -m transaljam seq2seq test --adapter $MODELS/mt5-original-dual  --base $BASE --out $HYPS/mt5_dual_original.tsv
$PY -m transaljam seq2seq test --adapter $MODELS/mt5-augmented-dual --base $BASE --out $HYPS/mt5_dual_augmented.tsv
