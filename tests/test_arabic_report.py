"""Tests of the Arabic-passages report over the seeds."""
import unittest
from pathlib import Path

import _path  # noqa: F401
from transaljam import arabic_report, paths


class ArabicVarianceTest(unittest.TestCase):
    """``arabic-report --runs DIR``: mean and std over the seeds of every system of the paper."""

    def setUp(self):
        import shutil
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for seed in (1, 2):
            shutil.copy(paths.HYPOTHESES / "rnn_dual_augmented.tsv", self.dir / f"rnn_dual_augmented__seed{seed}.tsv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_identical_seeds_give_the_shipped_row_and_no_spread(self):
        entries = arabic_report.over_seeds(self.dir)
        by = {s["id"]: (runs, seeds) for s, runs, seeds in entries}
        runs, seeds = by["rnn_dual_augmented"]
        self.assertEqual((len(runs), seeds), (3, [0, 1, 2]))
        mean, std = arabic_report.stats(runs)
        self.assertTrue(all(d == 0 for d in std))
        paper = {s["id"]: s for s in arabic_report.read_systems()}["rnn_dual_augmented"]
        pairs = arabic_report.read_tsv(arabic_report.paths.GROUND_TRUTH)
        shipped, _ = arabic_report.report(arabic_report.system_hypotheses(paper, False, pairs), [t for _, t in pairs])
        self.assertAlmostEqual(mean[2], shipped[2], places=9)
        for single in ("rulebase", "claude_opus_5_5"):                    # not trained: one run, no spread
            self.assertEqual(len(by[single][0]), 1)
        self.assertNotIn("byt5_augmented", by)                            # trained and without a file: left out

    def test_the_latex_has_one_row_per_system_and_the_spread(self):
        text = arabic_report.variance_latex(arabic_report.over_seeds(self.dir))
        self.assertIn(r"RNN dual: Arabic + rulebase & ", text)
        self.assertIn(r"\pmstd{0.0}", text)
        self.assertIn(r"\label{tab:arabic-variance}", text)
