import unittest

import _path  # noqa: F401
from aljamiagen import metrics


class LevenshteinTest(unittest.TestCase):
    def test_distances(self):
        self.assertEqual(metrics.levenshtein("", ""), 0)
        self.assertEqual(metrics.levenshtein("abc", "abc"), 0)
        self.assertEqual(metrics.levenshtein("abc", ""), 3)
        self.assertEqual(metrics.levenshtein("kitten", "sitting"), 3)


class CerTest(unittest.TestCase):
    def test_identity_and_one_substitution(self):
        self.assertEqual(metrics.cer("abcd", "abcd"), 0)
        self.assertAlmostEqual(metrics.cer("abxd", "abcd"), 0.25)

    def test_spaces_are_ignored(self):
        self.assertEqual(metrics.cer("a b  c", "abc"), 0)

    def test_nfc_and_nfd_are_equal(self):
        self.assertEqual(metrics.cer("\u1e0fe", "ḏe"), 0)

    def test_diacritics_only_difference(self):
        arabic_with, arabic_without = "ذَا", "ذا"
        self.assertGreater(metrics.cer(arabic_without, arabic_with, keep_diacritics=True), 0)
        self.assertEqual(metrics.cer(arabic_without, arabic_with, keep_diacritics=False), 0)
        self.assertEqual(metrics.cer("ḏe", "de", keep_diacritics=False), 0)   # Latin marks too

    def test_empty_reference_does_not_divide_by_zero(self):
        self.assertEqual(metrics.cer("", ""), 0)
        self.assertEqual(metrics.cer("a", ""), 1)

    def test_corpus_cer_is_micro_averaged(self):
        pairs = [("ab", "ab"), ("xxxx", "abcd")]
        self.assertAlmostEqual(metrics.corpus_cer(pairs), 4 / 6)
        self.assertEqual(metrics.corpus_cer([]), 0)


if __name__ == "__main__":
    unittest.main()


class MaskedCerTest(unittest.TestCase):
    def test_arabic_between_stars_is_not_scored(self):
        self.assertEqual(metrics.corpus_cer_masked([("ab", "a*zz*b")]), 0)
        self.assertEqual(metrics.corpus_cer_masked([("a zz b", "a *zz* b")]), 0)
        self.assertGreater(metrics.corpus_cer_masked([("ac", "a*zz*b")]), 0)

    def test_span_closed_at_line_start(self):
        chars, flags = metrics.masked_chars("hīm* fijo *ab* c", False)
        self.assertEqual(chars, "himfijoabc")
        self.assertEqual(flags, [True] * 3 + [False] * 4 + [True] * 2 + [False])

    def test_no_stars_equals_plain_cer(self):
        self.assertAlmostEqual(metrics.corpus_cer_masked([("abxd", "abcd")]), 0.25)


class ApostropheTest(unittest.TestCase):
    def test_apostrophes_are_ignored(self):
        self.assertEqual(metrics.cer("deste", "d'este"), 0)
        self.assertEqual(metrics.cer("sobrel", "sobr’el"), 0)
        self.assertEqual(metrics.corpus_cer_masked([("deste", "d'este")]), 0)
