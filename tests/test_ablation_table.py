import shutil
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from aljamiagen.augment.ablation import series
from transaljam import ablation, paths


class AblationTableTest(unittest.TestCase):
    """The table, with shipped hypotheses standing in for the runs of the sets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        files = sorted(paths.HYPOTHESES.glob("*.tsv"))[:4]
        names = ["add-00-baseline", "add-01-dental", "add-09-bare", "drop-dental"]
        for name, file in zip(names, files):
            shutil.copy(file, self.dir / f"{name}__seed0.tsv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows_in_the_order_of_the_series_with_deltas(self):
        rows = {r["set"]: r for r in ablation.summarise(self.dir)}
        self.assertEqual([r["set"] for r in ablation.summarise(self.dir)],
                         [n for n in series("all") if n in rows])
        self.assertEqual(rows["add-00-baseline"]["change"], "baseline (noise only)")
        self.assertEqual(rows["add-01-dental"]["change"], "+ dental")
        self.assertEqual(rows["drop-dental"]["change"], "- dental")
        self.assertEqual(rows["add-00-baseline"]["delta"], "")                      # nothing before the baseline
        step = float(rows["add-01-dental"]["cer"]) - float(rows["add-00-baseline"]["cer"])
        self.assertAlmostEqual(float(rows["add-01-dental"]["delta"]), step, delta=0.011)      # rates are rounded to 0.01
        self.assertEqual(rows["add-09-bare"]["delta"], "")                           # add-08 has not run: no delta
        drop = float(rows["drop-dental"]["cer"]) - float(rows["add-09-bare"]["cer"])
        self.assertAlmostEqual(float(rows["drop-dental"]["delta"]), drop, delta=0.011)     # against the whole augmentation

    def test_several_seeds_give_a_mean_and_a_std(self):
        shutil.copy(next(iter(sorted(paths.HYPOTHESES.glob("*.tsv")))), self.dir / "add-00-baseline__seed1.tsv")
        row = {r["set"]: r for r in ablation.summarise(self.dir)}["add-00-baseline"]
        self.assertEqual(row["seeds"], "0 1")
        self.assertNotEqual(row["cer_std"], "")

    def test_main_writes_the_tsv_and_the_latex(self):
        ablation.main(["--runs", str(self.dir), "--out", str(self.dir / "t.tsv"), "--latex", str(self.dir / "t.tex")])
        header = (self.dir / "t.tsv").read_text(encoding="utf-8").split("\n")[0].split("\t")
        self.assertEqual(header, ablation.COLUMNS)
        self.assertIn("\\toprule", (self.dir / "t.tex").read_text(encoding="utf-8"))

    def test_an_empty_directory_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(ablation.summarise(empty), [])
            ablation.main(["--runs", empty])


if __name__ == "__main__":
    unittest.main()
