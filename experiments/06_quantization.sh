#!/usr/bin/env bash
# CER of the models at lower precision (fp32, bf16, fp16, dynamic int8 on the CPU, bitsandbytes int8 and nf4): same 823 test lines,
# same beam 5.  Needs the models in models/ (scripts/hf_models.py download) and `pip install bitsandbytes` for the last two precisions.
# About 10 minutes on one RTX 3090 + 16 CPU cores (the dynamic int8 runs are on the CPU); then the CPU speed, 2 hours
# with no other job on the machine (the timings need the cores to themselves).  Writes results/quantization/*.tsv and results/tables/quantization.tsv.
source "$(dirname "$0")/common.sh"
$PY -m transaljam quantization --models byt5-augmented-dual rnn-augmented-dual --precisions fp32 int8 bnb-int8 nf4
CUDA_VISIBLE_DEVICES= $PY -m transaljam quantization --cpu-speed --models rnn-augmented-dual byt5-augmented-dual --precisions fp32 int8 bnb-int8 nf4
