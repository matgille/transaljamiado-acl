"""The quantisation table is consistent with the stored hypotheses (no model needed): every row recomputes from its file."""
import unittest

import _path  # noqa: F401
from transaljam import paths, quantization
from transaljam.data import read_tsv
from transaljam.score import read_hypotheses


class QuantizationTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = quantization.read_table()
        cls.refs = [t for _, t in read_tsv(paths.GROUND_TRUTH)]

    def test_table_exists_with_the_columns(self):
        self.assertEqual(len(self.rows), 6)
        self.assertEqual(list(self.rows[0]), quantization.COLUMNS)

    def test_every_row_recomputes_from_its_hypotheses(self):
        for row in self.rows:
            hyps = read_hypotheses(quantization.HYPOTHESES / f"{row['model']}__{row['precision']}.tsv", len(self.refs))
            got = quantization.rates(hyps, self.refs)
            for key, value in got.items():
                self.assertEqual(row[key], value, f"{row['model']} {row['precision']} {key}")

    def test_lower_precision_is_smaller(self):
        by = {(r["model"], r["precision"]): float(r["size_mb"]) for r in self.rows}
        for (model, precision), size in by.items():
            if precision != "fp32" and (model, "fp32") in by:
                self.assertLess(size, by[(model, "fp32")], f"{model} {precision}")

    def test_fp32_is_close_to_the_paper(self):
        paper = {"byt5-augmented-dual": 0.0556, "rnn-augmented-dual": 0.0523}
        for row in self.rows:
            if row["precision"] == "fp32" and row["model"] in paper:
                self.assertAlmostEqual(float(row["cer"]), paper[row["model"]], delta=0.003, msg=row["model"])

    def test_bitsandbytes_rows_are_never_for_the_rnn(self):
        self.assertFalse([r for r in self.rows if r["model"].startswith("rnn") and r["precision"] in ("bnb-int8", "nf4")])


class CpuSpeedTableTest(unittest.TestCase):
    def test_four_settings_per_model_and_consistent_rates(self):
        import csv
        with open(quantization.SPEED_TABLE, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertAlmostEqual(float(row["ms_per_line"]), 1000 * float(row["seconds"]) / int(row["lines"]), delta=3)
            self.assertAlmostEqual(float(row["lines_per_s"]) / (int(row["lines"]) / float(row["seconds"])), 1, delta=0.02)   # seconds are rounded to 0.1

    def test_cpu_cer_is_close_to_the_gpu_table(self):
        import csv
        with open(quantization.SPEED_TABLE, encoding="utf-8", newline="") as handle:
            full = {(r["model"], r["precision"]): r for r in csv.DictReader(handle, delimiter="\t") if r["lines"] == "823"}
        table = {(r["model"], r["precision"]): r for r in quantization.read_table()}
        for key, row in full.items():
            self.assertAlmostEqual(float(row["cer"]), float(table[key]["cer"]), delta=0.005, msg=key)


if __name__ == "__main__":
    unittest.main()
