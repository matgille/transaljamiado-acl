#!/usr/bin/env bash
# What a wrong letter costs in CER: the share of every reference letter in the error rate of the paper's main systems.
# No GPU; writes results/tables/letter_cost.tsv.
source "$(dirname "$0")/common.sh"
$PY -m transaljam letter-cost
