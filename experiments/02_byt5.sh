#!/usr/bin/env bash
# ByT5-small + LoRA, four models (about 1.5 h each on one RTX 3090/4090-class GPU for the 10 epochs):
#   original data, augmented data, and the two dual-input ("--draft") counterparts.
source "$(dirname "$0")/common.sh"
COMMON="--model byt5 --epochs 10 --lr 1e-4 --warmup 200"

# original (non-augmented) and augmented data: LoRA rank 256 (alpha 512, no dropout), effective batch 16 x 8 = 128
for kind in synthetic:byt5-original augmented:byt5-augmented; do
  d=${kind%%:*}; n=${kind#*:}
  $PY -m transaljam seq2seq train $COMMON --rank 256 --dropout 0 --batch-size 16 --accum 8 \
      --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n
done

# dual input (abjad TAB rule-based draft): LoRA rank 64 (alpha 128, dropout 0.1), effective batch 64 x 2 = 128
for kind in synthetic:byt5-original-dual augmented:byt5-augmented-dual; do
  d=${kind%%:*}; n=${kind#*:}
  $PY -m transaljam seq2seq train $COMMON --draft --rank 64 --dropout 0.1 --batch-size 64 --accum 2 \
      --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n
done

# test: hypotheses of the table (beam 5), then the purged variants (source without the letter ه)
test_one() {   # model-dir  system-id  [purged]
  if [ "${3:-}" = purged ]; then
    $PY -m transaljam seq2seq test --adapter $MODELS/$1 --purge ه --out $HYPS/$2_purged.tsv
  else
    $PY -m transaljam seq2seq test --adapter $MODELS/$1 --out $HYPS/$2.tsv
  fi
}
test_one byt5-original byt5_original;           test_one byt5-original byt5_original purged
test_one byt5-augmented byt5_augmented;         test_one byt5-augmented byt5_augmented purged
test_one byt5-original-dual byt5_dual_original
test_one byt5-augmented-dual byt5_dual_augmented
