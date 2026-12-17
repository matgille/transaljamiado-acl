import unicodedata as ud
import unittest

import _path  # noqa: F401
from aljamiagen import latin_to_abjad
from aljamiagen.normalize import clean_latin
from aljamiagen.rules import load_rules


class GoldWordsTest(unittest.TestCase):
    CASES = {
        "ḏe": "ذَا",
        "ser": "شَارْ",
        "una": "اُنَ",
        "ḏīxo": "ذِيشُ",
        "pues que": "بُّوَاشْ كَا",
        "quiere": "كِيَارَا",
        "A": "اَ",
    }

    def test_words(self):
        for latin, abjad in self.CASES.items():
            with self.subTest(latin=latin):
                self.assertEqual(ud.normalize("NFD", latin_to_abjad(latin)), ud.normalize("NFD", abjad))


class ContextRulesTest(unittest.TestCase):
    def test_lookbehind_on_arabic_vowel(self):
        # "br" after a vowel defaults to the sukūn form, after a consonant to the helper-vowel form
        self.assertEqual(latin_to_abjad("abra"), "اَبْرَ")
        self.assertEqual(latin_to_abjad("nbra"), "نْبَرَ")

    def test_latin_to_latin_rule(self):
        self.assertEqual(latin_to_abjad("qvera"), latin_to_abjad("quera"))

    def test_word_initial_y(self):
        self.assertTrue(latin_to_abjad("y").startswith("اِ"))


class InputHandlingTest(unittest.TestCase):
    def test_output_is_nfd(self):
        for text in ("ḏe ser una", "chico niño", "ḏīxo", "abra nbra"):
            out = latin_to_abjad(text)
            self.assertEqual(out, ud.normalize("NFD", out))

    def test_empty_and_blank(self):
        self.assertEqual(latin_to_abjad(""), "")
        self.assertEqual(latin_to_abjad("   "), "")

    def test_lines_are_independent(self):
        self.assertEqual(latin_to_abjad("ḏe\nser"), latin_to_abjad("ḏe") + "\n" + latin_to_abjad("ser"))

    def test_nfc_equals_nfd(self):
        self.assertEqual(latin_to_abjad("\u1e0fe"), latin_to_abjad("ḏe"))

    def test_case_digits_and_asterisks_ignored(self):
        self.assertEqual(latin_to_abjad("*Ser* 12"), latin_to_abjad("ser"))

    def test_unknown_accents_are_folded(self):
        self.assertEqual(latin_to_abjad("ā"), latin_to_abjad("a"))

    def test_clean_latin_keeps_known_characters(self):
        known = load_rules().known
        self.assertEqual(clean_latin("Ḏē  *x*", known), ud.normalize("NFKC", "ḏe x"))


class SamplingTest(unittest.TestCase):
    TEXT = "meino meino meino meino meino meino pra pra pra pra pra pra"

    def test_default_is_deterministic(self):
        self.assertEqual(latin_to_abjad(self.TEXT), latin_to_abjad(self.TEXT))

    def test_seed_reproduces(self):
        a = latin_to_abjad(self.TEXT, sample=True, seed=7)
        self.assertEqual(a, latin_to_abjad(self.TEXT, sample=True, seed=7))

    def test_sampling_varies_across_seeds(self):
        outputs = {latin_to_abjad(self.TEXT, sample=True, seed=s) for s in range(20)}
        self.assertGreater(len(outputs), 1)

    def test_sampling_stays_within_the_options(self):
        sampled = latin_to_abjad("meino", sample=True, seed=3)
        (group,) = [g for g in load_rules().groups if g.regexp == "ei(?![aeiou])"]
        self.assertTrue(any(o.abjad in sampled for o in group.options))

    def test_custom_rules_path(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.tsv"
            path.write_text("Latin\tAbjad\tUnicode\tPosition\tProbs\tRegexp\tordre\na\tب\t\t\t\ta\t1\n", encoding="utf-8")
            self.assertEqual(latin_to_abjad("aa", rules=str(path)), "بب")


if __name__ == "__main__":
    unittest.main()
