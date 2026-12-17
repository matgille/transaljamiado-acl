#!/usr/bin/env bash
# The byte RNN (25.8 M parameters), single and dual input, on original and augmented data; 10 epochs.
# All the tricks of the paper are switches: label smoothing, decoder input dropout, CTC head (training only), scheduled sampling,
# guided attention, zoneout, EMA of the weights, average of the last 5 epochs.
source "$(dirname "$0")/common.sh"
TRICKS="--epochs 10 --smoothing 0.1 --input-dropout 0.05 --ctc 0.3 --sampling 0.25 --guided 0.1 --zoneout 0.1 --ema 0.999 --average 5"

for kind in synthetic:rnn-original augmented:rnn-augmented; do
  d=${kind%%:*}; n=${kind#*:}
  # single input: batch 96, learning rate 2e-3, 2000 warm-up steps (the defaults)
  $PY -m transaljam rnn-train $TRICKS --batch 96 --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n
  # dual input (the rulebase draft is a second source of the same encoder): batch 48 (96 does not fit in 24 GB), lr 1.4e-3, warm-up 4000
  $PY -m transaljam rnn-train $TRICKS --dual --batch 48 --lr 1.4e-3 --warmup 4000 \
      --train data/$d/train.tsv --dev data/$d/dev.tsv --out $MODELS/$n-dual
done

# test (beam 5): best epoch (best.pt, EMA weights) and the average of the last 5 epochs (average.pt); purged = source without ه
for m in rnn-original:rnn_original rnn-augmented:rnn_augmented; do
  d=${m%%:*}; id=${m#*:}
  $PY -m transaljam rnn-test --weights $MODELS/$d/best.pt    --out $HYPS/${id}_best.tsv
  $PY -m transaljam rnn-test --weights $MODELS/$d/average.pt --out $HYPS/${id}_avg.tsv
  $PY -m transaljam rnn-test --weights $MODELS/$d/best.pt    --purge ه --out $HYPS/${id}_best_purged.tsv
  $PY -m transaljam rnn-test --weights $MODELS/$d/average.pt --purge ه --out $HYPS/${id}_avg_purged.tsv
done
$PY -m transaljam rnn-test --dual --weights $MODELS/rnn-augmented-dual/best.pt --out $HYPS/rnn_dual_augmented.tsv
$PY -m transaljam rnn-test --dual --weights $MODELS/rnn-augmented-dual/best.pt --purge ه --out $HYPS/rnn_dual_augmented_purged.tsv
$PY -m transaljam rnn-test --dual --weights $MODELS/rnn-original-dual/best.pt --out $HYPS/rnn_dual_original.tsv
