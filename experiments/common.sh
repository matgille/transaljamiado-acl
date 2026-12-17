# Shared by the experiment scripts. Run them from the repository root:  bash experiments/02_byt5.sh
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
PY="${PY:-python3}"
MODELS="${MODELS:-models}"            # trained models go here (not tracked by git: see README "Pretrained models")
OOD=data/ground_truth/ood_test.tsv
HYPS=results/hypotheses               # one TSV per system: the files `make tables` scores
