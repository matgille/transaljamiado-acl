"""The data of the paper is complete, unchanged, and the ground truth is never trained on."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from transaljam import paths
from transaljam.data import read_tsv

DATA = paths.DATA
EXPECTED_LINES = {"synthetic/train.tsv": 98999, "synthetic/dev.tsv": 1000, "synthetic/test.tsv": 1000,
                  "augmented/train.tsv": 93529, "augmented/dev.tsv": 951, "augmented/test.tsv": 939,
                  "ground_truth/ood_test.tsv": 823, "ground_truth/dev_manuscript.tsv": 39}


class ReadTsvTest(unittest.TestCase):
    def write(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "x.tsv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_header_without_arabic_is_skipped(self):
        self.assertEqual(read_tsv(self.write("abjad\tlatin\nبَ\tba\n")), [("بَ", "ba")])

    def test_no_header_keeps_the_first_line(self):
        self.assertEqual(read_tsv(self.write("بَ\tba\nجَ\tja\n")), [("بَ", "ba"), ("جَ", "ja")])


class ChecksumTest(unittest.TestCase):
    def test_every_file_matches_SHA256SUMS(self):
        listed = [line.split(None, 1) for line in (DATA / "SHA256SUMS").read_text().splitlines() if line.strip()]
        self.assertEqual(len(listed), len(EXPECTED_LINES))
        for digest, name in listed:
            name = name.strip().lstrip("*")
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), digest, name)


class SizesTest(unittest.TestCase):
    def test_pair_counts(self):
        for name, expected in EXPECTED_LINES.items():
            self.assertEqual(len(read_tsv(DATA / name)), expected, name)

    def test_ground_truth_columns(self):
        header = (DATA / "ground_truth" / "ood_test.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
        self.assertEqual(header, ["abjad", "latin", "break", "doc"])

    def test_one_third_of_the_ground_truth_quotes_arabic(self):
        starred = sum("*" in t for _, t in read_tsv(paths.GROUND_TRUTH))
        self.assertEqual(starred, 332)


class NoLeakTest(unittest.TestCase):
    """Neither the 823 manuscript lines nor the 39 dev lines occur in any training, dev or test set (Arabic or Latin side)."""

    def test_ground_truth_is_disjoint_from_all_synthetic_sets(self):
        truth = {"ood": read_tsv(paths.GROUND_TRUTH), "ms": read_tsv(paths.DEV_MANUSCRIPT)}
        for kind in ("synthetic", "augmented"):
            for split in ("train", "dev", "test"):
                pairs = read_tsv(DATA / kind / f"{split}.tsv")
                arabic, latin = {a for a, _ in pairs}, {t for _, t in pairs}
                for name, rows in truth.items():
                    self.assertFalse(arabic & {a for a, _ in rows}, f"{name} vs {kind}/{split} (Arabic)")
                    self.assertFalse(latin & {t for _, t in rows}, f"{name} vs {kind}/{split} (Latin)")

    def test_ood_and_manuscript_dev_are_disjoint(self):
        self.assertFalse({a for a, _ in read_tsv(paths.GROUND_TRUTH)} & {a for a, _ in read_tsv(paths.DEV_MANUSCRIPT)})

    def test_synthetic_train_and_test_share_no_latin_line(self):
        train = {t for _, t in read_tsv(DATA / "synthetic" / "train.tsv")}
        self.assertFalse(train & {t for _, t in read_tsv(DATA / "synthetic" / "test.tsv")})


if __name__ == "__main__":
    unittest.main()


class GroundTruthOverrideTest(unittest.TestCase):
    """TRANSALJAM_GROUND_TRUTH points every command to another test file (a corrected copy of the ground truth)."""

    def run_paths(self, **env):
        import os
        import subprocess
        import sys
        out = subprocess.run([sys.executable, "-c", "from transaljam import paths; print(paths.GROUND_TRUTH)"], capture_output=True, text=True,
                             env={**{k: v for k, v in os.environ.items() if k != "TRANSALJAM_GROUND_TRUTH"}, "PYTHONPATH": str(_path.SRC), **env})
        return out.stdout.strip()

    def test_default_and_override(self):
        self.assertTrue(self.run_paths().endswith("data/ground_truth/ood_test.tsv"))
        self.assertEqual(self.run_paths(TRANSALJAM_GROUND_TRUTH="/somewhere/corrected.tsv"), "/somewhere/corrected.tsv")
