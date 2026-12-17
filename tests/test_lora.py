import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from aljamiagen.baselines import lora


class PromptTest(unittest.TestCase):
    def test_byte_budget_counts_nfd_bytes(self):
        self.assertEqual(lora.byte_budget("ḏ", 8), len("ḏ".encode()) + 8)


class ScoreTest(unittest.TestCase):
    def test_diacritics_and_case_are_ignored(self):
        scores = lora.scores(["Ansi como dize"], ["ansi cómo ḏize"])
        self.assertEqual(scores["plain"], 0)
        self.assertGreater(scores["marks"], 0)

    def test_cased_score_sees_case(self):
        scores = lora.scores(["Ansi"], ["ansi"])
        self.assertEqual(scores["marks"], 0)
        self.assertGreater(scores["cased"], 0)

    def test_folded_letters(self):
        for marked, plain in (("ḏ", "d"), ("ç", "c"), ("ñ", "n"), ("ī", "i"), ("ṭ", "t"), ("ṣ", "s")):
            self.assertEqual(lora.scores([plain], [marked])["plain"], 0, marked)


class FilesTest(unittest.TestCase):
    def test_read_pairs_and_hypotheses(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.tsv"
            path.write_text("abjad\tlatin\tbreak\nب\t ba \t\n\t\t\nج\tcha\n", encoding="utf-8")
            self.assertEqual(lora.read_pairs(path, header=True), [("ب", "ba"), ("ج", "cha")])
            self.assertEqual(len(lora.read_pairs(path)), 3)
            out = Path(folder) / "h.tsv"
            lora.write_hypotheses(out, ["a  b", "c"])
            self.assertEqual(out.read_text(encoding="utf-8"), "line\tlatin\n1\ta b\n2\tc\n")


if __name__ == "__main__":
    unittest.main()


class PurgeTest(unittest.TestCase):
    def test_letter_goes_with_its_marks(self):
        self.assertEqual(lora.purge("كَاهُ بَ", "ه"), "كَا بَ")
        self.assertEqual(lora.purge("بَ", "ه"), "بَ")
