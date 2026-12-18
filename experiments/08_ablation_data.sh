#!/usr/bin/env bash
# The data of the ablation study of the augmentation: 22 sets (add-00-baseline ... add-09-bare, drop-dental ... drop-spacing), about 25 MB each.
# No GPU, about 5 minutes on 8 cores; writes data/ablation/<set>/{train,dev,test}.tsv (not tracked) and results/tables/ablation_sets.tsv.
# To train on one set:  python -m transaljam seq2seq train --model byt5 --train data/ablation/add-03-ayn/train.tsv --dev data/ablation/add-03-ayn/dev.tsv ...
source "$(dirname "$0")/common.sh"
JOBS=${JOBS:-8}
$PY -m aljamiagen.augment.ablation build --source data/synthetic --out data/ablation --series all --seed 1 --jobs "$JOBS"
$PY -m aljamiagen.augment.ablation stats data/ablation --out results/tables/ablation_sets.tsv
