"""Where the repository keeps its data and results.

From a source checkout (``pip install -e .``) the root is the directory that holds ``data/`` and ``results/``.
Set ``TRANSALJAM_ROOT`` to use another checkout, for instance when the package is installed in a virtual environment.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("TRANSALJAM_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data"
RESULTS = ROOT / "results"
# 823 manuscript lines: the out-of-domain test set.  TRANSALJAM_GROUND_TRUTH points every command (test, score, variance ...) to another file, e.g. a corrected copy.
GROUND_TRUTH = Path(os.environ.get("TRANSALJAM_GROUND_TRUTH") or DATA / "ground_truth" / "ood_test.tsv")
DEV_MANUSCRIPT = DATA / "ground_truth" / "dev_manuscript.tsv"  # 39 manuscript lines: dev set, never trained on
SYSTEMS = RESULTS / "systems.tsv"
HYPOTHESES = RESULTS / "hypotheses"
