"""The seed-variance report, on hypotheses built from the shipped ones (no training)."""
import shutil
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from transaljam import paths, variance


class VarianceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paper_run_is_the_first_seed(self):
        shutil.copy(paths.HYPOTHESES / "byt5_augmented.tsv", self.dir / "byt5_augmented__seed1.tsv")
        found, _ = variance.collect(self.dir)
        self.assertEqual(sorted(found["byt5_augmented"]), [1, 42])
        found, _ = variance.collect(self.dir)
        shutil.copy(paths.HYPOTHESES / "rnn_augmented_best.tsv", self.dir / "rnn_augmented_best__seed1.tsv")
        self.assertEqual(sorted(variance.collect(self.dir)[0]["rnn_augmented_best"]), [0, 1])

    def test_identical_runs_have_no_spread_and_the_table_cer(self):
        for seed in (1, 2):
            shutil.copy(paths.HYPOTHESES / "byt5_dual_augmented.tsv", self.dir / f"byt5_dual_augmented__seed{seed}.tsv")
        (row,) = variance.summarise(self.dir)
        self.assertEqual((row["runs"], row["seeds"]), (3, "1 2 42"))
        self.assertEqual(row["cer_mean"], "5.07")                        # the table's CER
        self.assertEqual(float(row["cer_std"]), 0.0)
        self.assertEqual(float(row["cer_diac_std"]), 0.0)                # the spread of the CER with diacritics and of the SER too
        self.assertEqual(float(row["ser_std"]), 0.0)
        self.assertGreater(float(row["cer_diac_mean"]), float(row["cer_mean"]))
        self.assertEqual(row["ser_mean"], "19.66")                       # the table's SER of the dual ByT5
        for column in ("cer_diac_mean", "cer_diac_std", "ser_mean", "ser_std"):
            self.assertIn(column, variance.COLUMNS)

    def test_runs_only_never_takes_the_shipped_run(self):
        """After a new ground truth the paper's run is the file of the directory too; the shipped hypotheses (the old test set) are not used."""
        shutil.copy(paths.HYPOTHESES / "byt5_augmented.tsv", self.dir / "byt5_augmented__seed1.tsv")
        found, _ = variance.collect(self.dir, with_paper_run=False)
        self.assertEqual(sorted(found["byt5_augmented"]), [1])
        (row,) = variance.summarise(self.dir, with_paper_run=False)
        self.assertEqual((row["runs"], row["seeds"]), (1, "1"))
        shutil.copy(paths.HYPOTHESES / "byt5_augmented.tsv", self.dir / "byt5_augmented__seed42.tsv")
        self.assertEqual(sorted(variance.collect(self.dir, with_paper_run=False)[0]["byt5_augmented"]), [1, 42])

    def test_two_runs_give_no_std(self):
        # seed 42 is the paper's seed number for a system without extra runs of its own: the file given as seed 42 stands in for it
        shutil.copy(paths.HYPOTHESES / "claude_opus_5_5.tsv", self.dir / "claude_opus_5_5__seed42.tsv")
        shutil.copy(paths.HYPOTHESES / "claude_opus_5_5.tsv", self.dir / "claude_opus_5_5__seed7.tsv")
        (row,) = variance.summarise(self.dir)
        self.assertEqual((row["runs"], row["cer_std"]), (2, ""))

    def test_empty_directory(self):
        self.assertEqual(variance.summarise(self.dir), [])


class SbatchTest(unittest.TestCase):
    def test_the_array_covers_every_model_twice(self):
        text = (paths.ROOT / "variance_h100.sbatch").read_text(encoding="utf-8") if (paths.ROOT / "variance_h100.sbatch").exists() else ""
        if not text:
            self.skipTest("variance_h100.sbatch is git-ignored and absent from this checkout")
        self.assertIn("#SBATCH --array=0-23", text)
        import re
        ids = re.findall(r'^  "([a-z0-9_]+)\|', text, re.M)
        self.assertEqual(len(ids), 12)
        systems = {s["id"] for s in __import__("transaljam.score", fromlist=["x"]).read_systems()}
        self.assertTrue(set(ids) <= systems)


if __name__ == "__main__":
    unittest.main()
