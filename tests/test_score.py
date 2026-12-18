"""The tables of the paper are recomputed from the shipped hypotheses and equal the shipped files."""
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from transaljam import arabic_report, paths, score
from transaljam.data import read_tsv

TABLES = paths.RESULTS / "tables"


class SystemsTest(unittest.TestCase):
    systems = score.read_systems()

    def test_labels_and_ids_are_unique(self):
        self.assertEqual(len({s["id"] for s in self.systems}), len(self.systems))
        self.assertEqual(len({s["label"] for s in self.systems}), len(self.systems))

    def test_groups_are_known(self):
        self.assertTrue({s["group"] for s in self.systems} <= {g for g, _ in score.GROUPS})

    def test_every_hypothesis_file_exists_with_one_row_per_reference_line(self):
        for s in self.systems:
            for key in ("plain", "purged"):
                if s[key]:
                    rows = score.read_hypotheses(paths.HYPOTHESES / s[key], 823)
                    self.assertEqual(len(rows), 823, s[key])

    def test_no_blt_system(self):
        self.assertFalse([s for s in self.systems if "blt" in s["id"].lower() or "BLT" in s["label"]])

    def test_wrong_number_of_hypotheses_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "h.tsv"
            path.write_text("line\tlatin\n1\ta\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                score.read_hypotheses(path, 5)


class ResultsTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = score.build_table()

    def test_equals_the_shipped_table(self):
        shipped = [l.split("\t") for l in (TABLES / "ood_table.tsv").read_text(encoding="utf-8").splitlines()][1:]
        self.assertEqual(self.rows, shipped)

    def row(self, label, purged="False", diacritics="False"):
        return next(r for r in self.rows if r[:3] == [label, purged, diacritics])

    def test_headline_numbers(self):
        self.assertEqual(self.row("Rulebase")[3], "0.0821")
        self.assertEqual(self.row("ByT5 augmented")[3], "0.0591")
        self.assertEqual(self.row("RNN dual: Arabic + rulebase")[3], "0.0454")
        self.assertEqual(self.row("Claude Opus 5.5")[3], "0.0478")

    def test_the_numbers_before_the_line_end_hyphens_were_left_out_are_still_reproducible(self):
        """The earlier scoring (hyphens at the end of a line counted) stays available: 8.69 for the rulebase, 6.39 for ByT5 augmented, 5.13 for Claude on the revised ground truth (8.93, 6.57, 5.43 on the first one)."""
        from transaljam import metrics
        pairs = read_tsv(paths.GROUND_TRUTH)
        refs = [t for _, t in pairs]
        systems = {s["id"]: s for s in score.read_systems()}
        with metrics.line_end_hyphens_kept():
            for system_id, expected in (("rulebase", "0.0869"), ("byt5_augmented", "0.0639"), ("claude_opus_5_5", "0.0513")):
                hyps = score.system_hypotheses(systems[system_id], False, pairs)
                self.assertEqual(f"{score.score(hyps, refs)['cer']:.4f}", expected, system_id)

    def test_diacritics_never_lower_the_cer(self):
        for r in self.rows:
            if r[2] == "False":
                self.assertGreaterEqual(float(self.row(r[0], r[1], "True")[3]), float(r[3]) - 1e-9, r[0])

    def test_augmentation_helps_every_trained_family(self):
        cer = lambda label: float(self.row(label)[3])
        self.assertLess(cer("ByT5 augmented"), cer("ByT5 base"))
        self.assertLess(cer("RNN"), cer("RNN original data"))
        self.assertLess(cer("mT5 augmented"), cer("mT5 original data"))

    def test_latex_matches_the_shipped_file(self):
        text = score.latex(self.rows, score.read_systems())
        self.assertEqual(text, (TABLES / "ood.tex").read_text(encoding="utf-8"))
        self.assertIn(r"\label{tab:ood}", text)
        self.assertNotIn("BLT", text)


class ArabicReportTest(unittest.TestCase):
    def test_tables_equal_the_shipped_files(self):
        with tempfile.TemporaryDirectory() as folder:
            tsv, tex = Path(folder) / "a.tsv", Path(folder) / "a.tex"
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                arabic_report.main(["--out", str(tsv), "--latex", str(tex)])
            self.assertEqual(tsv.read_text(encoding="utf-8"), (TABLES / "arabic_report.tsv").read_text(encoding="utf-8"))
            self.assertEqual(tex.read_text(encoding="utf-8"), (TABLES / "arabic.tex").read_text(encoding="utf-8"))

    def test_arabic_passages_are_harder_than_the_aljamiado_for_every_system(self):
        rows = [l.split("\t") for l in (TABLES / "arabic_report.tsv").read_text(encoding="utf-8").splitlines()][1:]
        self.assertEqual(len(rows), len(arabic_report.PAPER_SYSTEMS))
        for row in rows:
            self.assertGreater(float(row[-1]), 0, row[0])


if __name__ == "__main__":
    unittest.main()
