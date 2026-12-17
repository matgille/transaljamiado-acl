import io
import unittest

import _path  # noqa: F401
from aljamiagen import rules

HEADER = "Latin\tAbjad\tUnicode\tPosition\tProbs\tRegexp\tordre\n"


def parse(body: str):
    return rules.parse_rules(io.StringIO(HEADER + body))


class BundledTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = rules.load_rules()

    def test_size(self):
        self.assertEqual(len(self.rules.rows), 325)
        self.assertEqual(len(self.rules.groups), 234)

    def test_groups_follow_ordre(self):
        ordres = [g.ordre for g in self.rules.groups]
        self.assertEqual(ordres, sorted(ordres))

    def test_probabilities_sum_to_one(self):
        for group in self.rules.groups:
            self.assertAlmostEqual(sum(o.prob for o in group.options), 1.0, places=6, msg=group.regexp)

    def test_non_adjacent_rows_of_one_regexp_are_merged(self):
        (group,) = [g for g in self.rules.groups if g.regexp == "ei(?![aeiou])"]
        self.assertEqual(len(group.options), 4)
        self.assertEqual(group.default.abjad, "َايْ")

    def test_known_characters(self):
        for char in "ḏçṣṭḥḫʿīū":
            self.assertIn(char, self.rules.known)

    def test_load_is_cached(self):
        self.assertIs(rules.load_rules(), rules.load_rules())


class MalformedTableTest(unittest.TestCase):
    def test_minimal_table(self):
        parsed = parse("a\tب\t\t\t\ta\t1\nb\tت\t\t\t\tb\t2\n")
        self.assertEqual([g.regexp for g in parsed.groups], ["a", "b"])
        self.assertEqual(parsed.groups[0].default.abjad, "ب")

    def test_duplicate_ordre(self):
        with self.assertRaises(rules.RuleError):
            parse("a\tب\t\t\t\ta\t1\nb\tت\t\t\t\tb\t1\n")

    def test_bad_regexp(self):
        with self.assertRaises(rules.RuleError):
            parse("a\tب\t\t\t\t(a\t1\n")

    def test_probabilities_must_sum_to_one(self):
        with self.assertRaises(rules.RuleError):
            parse("a\tب\t\t\t0.5\ta\t1\na\tت\t\t\t0.2\ta\t2\n")

    def test_bad_ordre(self):
        with self.assertRaises(rules.RuleError):
            parse("a\tب\t\t\t\ta\tx\n")

    def test_empty_table(self):
        with self.assertRaises(rules.RuleError):
            parse("")

    def test_rows_without_regexp_are_skipped(self):
        parsed = parse("note\t\t\t\t\t\t\na\tب\t\t\t\ta\t1\n")
        self.assertEqual(len(parsed.rows), 1)

    def test_load_from_path(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.tsv"
            path.write_text(HEADER + "a\tب\t\t\t\ta\t1\n", encoding="utf-8")
            self.assertEqual(len(rules.load_rules(str(path)).groups), 1)


if __name__ == "__main__":
    unittest.main()
