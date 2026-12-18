"""The metric the paper reports: dev CER and its variants (masking, diacritics, Arabic passages)."""
import unittest

import _path  # noqa: F401
from transaljam import arabic_report, metrics, score


class DevMetricTest(unittest.TestCase):
    def test_case_diacritics_spaces_and_apostrophes_are_ignored(self):
        self.assertEqual(metrics.corpus_cer([("dixo del", "dīxo d'el")]), 0)
        self.assertEqual(metrics.corpus_cer([("DIXO", "ḏixo")]), 0)

    def test_one_substitution_in_four_letters(self):
        self.assertAlmostEqual(metrics.corpus_cer([("dixa", "dixo")]), 0.25)

    def test_arabic_between_stars_is_not_scored_by_the_dev_metric(self):
        self.assertEqual(metrics.corpus_cer([("dixo zzzz", "dixo *muḥammad*")]), 0)

    def test_arabic_flags_follow_the_stars(self):
        flags = metrics.arabic_flags("a *bc* d")
        self.assertEqual("".join("1" if f else "0" for f in flags), "00111100")

    def test_marks_kept_makes_diacritics_count_and_is_reset(self):
        pairs = [("muhammad", "muḥammad")]
        self.assertEqual(metrics.detailed_report(pairs)["cer"], 0)
        with metrics.marks_kept():
            self.assertGreater(metrics.detailed_report(pairs)["cer"], 0)
        self.assertEqual(metrics.detailed_report(pairs)["cer"], 0)

    def test_detailed_report_counts_words_and_spaces(self):
        r = metrics.detailed_report([("de la casa", "de lacasa")])
        self.assertEqual((r["missed"], r["extra"]), (0, 1))          # one space too many
        self.assertGreater(r["wer"], 0)
        self.assertEqual(r["cer"], 0)


class TableScoringTest(unittest.TestCase):
    def test_table_scoring_scores_the_arabic_passages(self):
        self.assertEqual(score.score(["dixo muhammad"], ["dixo *muḥammad*"])["cer"], 0)
        self.assertGreater(score.score(["dixo zzzzzzzz"], ["dixo *muḥammad*"])["cer"], 0.5)

    def test_diacritics_option(self):
        self.assertEqual(score.score(["a"], ["ā"])["cer"], 0)
        self.assertGreater(score.score(["a"], ["ā"], diacritics=True)["cer"], 0)

    def test_purge_removes_the_letter_only(self):
        self.assertEqual(score.purge_letters("كَاهُ"), "كَاُ")        # the damma that followed the ه stays


class ArabicPartsTest(unittest.TestCase):
    ref = "dixo *abc* y"

    def test_arabic_part_counts_only_the_starred_characters(self):
        self.assertEqual(arabic_report.edits(self.ref, "dixo abd y", "arabic"), (1, 3))

    def test_rest_part_counts_only_the_other_characters(self):
        self.assertEqual(arabic_report.edits(self.ref, "dixo abd y", "rest"), (0, 5))
        self.assertEqual(arabic_report.edits(self.ref, "dixa abc y", "rest"), (1, 5))

    def test_all_part_is_the_sum(self):
        self.assertEqual(arabic_report.edits(self.ref, "dixa abd y", "all"), (2, 8))


if __name__ == "__main__":
    unittest.main()


class LineEndHyphenTest(unittest.TestCase):
    """The hyphens at the end of a line (a word broken over two lines) are not scored, in the reference or in the hypothesis."""

    def test_a_missing_or_an_extra_line_end_hyphen_costs_nothing(self):
        for hypothesis, reference in (("cuanto mas", "cuanto mas-"), ("cuanto mas-", "cuanto mas"), ("cuanto mas-", "cuanto mas-"),
                                      ("cuanto mas -  ", "cuanto mas"), ("cuanto mas\u2010", "cuanto mas")):
            self.assertEqual(metrics.masked_edits(hypothesis, reference)[0], 0, (hypothesis, reference))
        self.assertEqual(metrics.masked_edits("cuanto mas", "cuanto mas-")[1], 9)         # the hyphen is not in the scored length

    def test_a_hyphen_inside_the_line_is_still_scored(self):
        self.assertEqual(metrics.masked_edits("cuan to mas", "cuan-to mas")[0], 1)
        self.assertEqual(metrics.masked_edits("cuanto-mas", "cuanto mas")[0], 1)

    def test_it_applies_to_word_and_space_errors_too(self):
        report = metrics.detailed_report([("el libro", "el libro-"), ("de las", "de las-")])
        self.assertEqual((report["cer"], report["wer"], report["ser"]), (0.0, 0.0, 0.0))

    def test_the_earlier_scoring_is_available_and_resets(self):
        with metrics.line_end_hyphens_kept():
            self.assertEqual(metrics.masked_edits("cuanto mas", "cuanto mas-"), (1, 10))
        self.assertEqual(metrics.masked_edits("cuanto mas", "cuanto mas-"), (0, 9))
