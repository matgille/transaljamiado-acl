#!/usr/bin/env bash
# Every table of the paper from the hypotheses (no GPU, a few seconds).
source "$(dirname "$0")/common.sh"
$PY -m transaljam score --out results/tables/ood_table.tsv --latex results/tables/ood.tex
$PY -m transaljam arabic-report --out results/tables/arabic_report.tsv --latex results/tables/arabic.tex
