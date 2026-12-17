import csv
import unicodedata as ud
import unittest

import _path  # noqa: F401
from aljamiagen import dev


class DevDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(dev.DEV_FILE, encoding="utf-8", newline="") as handle:
            cls.rows = list(csv.DictReader(handle, delimiter="\t"))

    def test_structure(self):
        self.assertEqual(list(self.rows[0]), ["image", "line", "source", "target"])
        self.assertEqual(len(self.rows), 39)
        for row in self.rows:
            self.assertTrue(all(row[k].strip() for k in row), row)
            self.assertEqual(row["source"], ud.normalize("NFD", row["source"].strip()))    # Arabic: NFD
            self.assertEqual(row["target"], ud.normalize("NFKC", row["target"].strip()))   # Latin: NFKC

    def test_lines_are_numbered_per_image(self):
        images = {}
        for row in self.rows:
            images.setdefault(row["image"], []).append(int(row["line"]))
        self.assertEqual(len(images), 2)
        for numbers in images.values():
            self.assertEqual(numbers, list(range(1, len(numbers) + 1)))

    def test_no_separator_rows_left(self):
        for row in self.rows:
            self.assertNotIn("Element", row["source"])
            self.assertFalse(set(row["source"]) <= set("-"))

    def test_read_dev(self):
        pairs = dev.read_dev()
        self.assertEqual(len(pairs), 39)
        self.assertEqual(pairs[0][1], self.rows[0]["target"])

    def test_reference_latin(self):
        self.assertEqual(dev.reference_latin("se *Mahalab* su"), "se mahalab su")

    def test_report_runs(self):
        scores = dev.report(dev.read_dev())
        self.assertLess(scores["latin_to_abjad"]["diacritics"], 0.15)
        self.assertLess(scores["arabic_to_latin"]["diacritics"], 0.2)


class SpeedTest(unittest.TestCase):
    def test_speed_text_has_no_special_signs(self):
        with open(dev.SPEED_FILE, encoding="utf-8") as handle:
            text = handle.read()
        self.assertTrue(text.strip())
        for char in text:
            self.assertTrue(char.isalpha() or char in " \n", repr(char))

    def test_speed_report(self):
        result = dev.speed()
        self.assertGreater(result["texts"], 50)
        for direction in ("latin_to_abjad", "arabic_to_latin"):
            self.assertGreater(result[direction]["chars_per_s"], 0)
            self.assertLessEqual(result[direction]["median_ms"], result[direction]["max_ms"])
        self.assertLess(result["round_trip_cer"]["diacritics"], 0.3)
        self.assertEqual(len(result["worst_lines"]), 3)
        for direction in ("latin_to_abjad", "arabic_to_latin"):
            times = result[direction]["per_line_ms"]
            self.assertEqual(len(times), result["texts"])
            self.assertAlmostEqual(sum(times), result[direction]["total_ms"])


if __name__ == "__main__":
    unittest.main()
