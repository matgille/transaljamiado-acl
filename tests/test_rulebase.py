import unicodedata as ud
import unittest

import _path  # noqa: F401
from aljamiagen import arabic_to_latin, latin_to_abjad
from aljamiagen.baselines import rulebase


def nfd(text: str) -> str:
    """The expected Latin, in the form the package returns (NFKC)."""
    return ud.normalize("NFKC", text)


class WordsTest(unittest.TestCase):
    CASES = {
        "ذَا": "ḏe",
        "شَارْ": "ser",
        "اُنَ": "una",
        "ذِيسُ": "ḏīço",
        "بُّوَاشْ": "pues",
        "كَا": "que",
        "كِيَارَا": "quiere",
        "ءَانْ": "en",
        "اِ": "y",
        "ڢُوَا": "fue",
        "كَارَايَانْتَاشْ": "creyentes",
        "غَرَنْدِيَ": "grandia",
        "صَلَى": "ṣalá",
        "اَنَّبِي": "annabī",
    }

    def test_words(self):
        for arabic, latin in self.CASES.items():
            with self.subTest(arabic=arabic):
                self.assertEqual(arabic_to_latin(arabic), nfd(latin))

    def test_shadda_variants(self):
        self.assertEqual(arabic_to_latin("بَّ"), "pa")
        self.assertEqual(arabic_to_latin("شَّ"), "xa")
        self.assertEqual(arabic_to_latin("جَّ"), "cha")
        self.assertEqual(arabic_to_latin("نَّ"), "nna")

    def test_su_and_sus(self):
        self.assertEqual(arabic_to_latin("شُ"), "su")
        self.assertEqual(arabic_to_latin("شُشْ"), "sus")

    def test_lone_alif_kasra_before_article_and_after_closed_word(self):
        self.assertEqual(arabic_to_latin("اِلُشْ"), "ylos")
        self.assertEqual(arabic_to_latin("اُلُرْاِڢُوَا"), "uloryfue")

    def test_silent_final_ha_and_marked_ha(self):
        self.assertEqual(arabic_to_latin("نَه"), "na")
        self.assertEqual(arabic_to_latin("اَللَّهْ"), "alllah")

    def test_output_is_nfkc(self):
        for arabic in self.CASES:
            out = arabic_to_latin(arabic)
            self.assertEqual(out, nfd(out))

    def test_ignored_characters_and_lines(self):
        self.assertEqual(arabic_to_latin("؞ ذَا\nشَارْ"), nfd(" ḏe\nser"))

    def test_bare_waw_and_stray_maqsura(self):
        self.assertEqual(arabic_to_latin("بَو"), "bau")
        self.assertEqual(arabic_to_latin("ى"), nfd("á"))

    def test_empty_and_unknown(self):
        self.assertEqual(arabic_to_latin(""), "")
        self.assertEqual(arabic_to_latin("x1"), "x1")

    def test_round_trip_of_simple_words(self):
        for latin in ["ḏe", "ser", "una", "pues que"]:
            with self.subTest(latin=latin):
                self.assertEqual(arabic_to_latin(latin_to_abjad(latin)), nfd(latin))


class LetterTableTest(unittest.TestCase):
    def test_letter_table(self):
        table = rulebase.letter_table()
        self.assertEqual((table["ذ"], table["ش"], table["ك"], table["ب"]), ("ḏ", "s", "c", "b"))
        self.assertNotIn("َ", table)                 # marks are not letters
        self.assertEqual(rulebase.LETTERS["ص"], "ṣ")
        self.assertNotIn("ا", rulebase.LETTERS)      # seats are read by context

    def test_letter_table_from_a_custom_rule_set(self):
        import io
        from aljamiagen.rules import parse_rules
        header = "Latin\tAbjad\tUnicode\tPosition\tProbs\tRegexp\tordre\n"
        rules = parse_rules(io.StringIO(header + "b\tب\t\t\t\tb\t1\nv\tب\t\t\t\tv\t2\nbl\tبل\t\t\t\tbl\t3\n"))
        self.assertEqual(rulebase.letter_table(rules), {"ب": "b"})


if __name__ == "__main__":
    unittest.main()
