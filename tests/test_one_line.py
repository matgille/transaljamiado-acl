import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from transaljam.data import one_line
from transaljam.score import read_hypotheses


class OneLineTest(unittest.TestCase):
    """A generated text (above all from an untrained byte model) can hold any control character."""
    SEPARATORS = "\n\r\r\n\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029\t"

    def test_no_separator_survives(self):
        for char in self.SEPARATORS:
            out = one_line(f"a{char}b")
            self.assertEqual(out.splitlines(), [out], repr(char))
            self.assertNotIn("\t", out)
            self.assertEqual(out.replace(" ", ""), "ab", repr(char))

    def test_plain_text_and_empty_text_are_unchanged(self):
        self.assertEqual(one_line("el libro de ḏios"), "el libro de ḏios")
        self.assertEqual(one_line(""), "")

    def test_the_file_reads_back_with_the_right_number_of_lines(self):
        outputs = ["uno", "a\rb\x0bc\x1d\u2028d", "tres"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "h.tsv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("line\tlatin\n")
                for i, text in enumerate(outputs, 1):
                    handle.write(f"{i}\t{one_line(text)}\n")
            self.assertEqual(read_hypotheses(path, 3), ["uno", one_line(outputs[1]), "tres"])

    def test_a_stray_carriage_return_in_a_file_is_text_not_a_line_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "h.tsv")
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write("line\tlatin\n1\ta\rb\n2\tc\n")
            self.assertEqual(read_hypotheses(path, 2), ["a\rb", "c"])


if __name__ == "__main__":
    unittest.main()
