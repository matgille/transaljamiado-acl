"""Input format of the ByT5 / mT5 models (no torch needed): what the dual-input variants read."""
import unicodedata
import unittest

import _path  # noqa: F401
from aljamiagen.baselines.rulebase import arabic_to_latin
from transaljam import seq2seq

ARABIC = "دِيشُ"


class InputFormatTest(unittest.TestCase):
    def test_draft_is_arabic_tab_nfd_rulebase(self):
        text = seq2seq.with_draft(ARABIC)
        arabic, draft = text.split("\t")
        self.assertEqual(arabic, ARABIC)
        self.assertEqual(draft, unicodedata.normalize("NFD", arabic_to_latin(ARABIC)))

    def test_no_special_token_only_a_tab(self):
        self.assertEqual(seq2seq.with_draft(ARABIC).count("\t"), 1)

    def test_plain_input_is_untouched(self):
        self.assertEqual(seq2seq.build_sources([ARABIC], draft=False), [ARABIC])
        self.assertEqual(seq2seq.build_sources([ARABIC], draft=True), [seq2seq.with_draft(ARABIC)])

    def test_limits(self):
        self.assertEqual((seq2seq.max_source(False), seq2seq.max_source(True), seq2seq.MAX_TARGET), (511, 1024, 511))

    def test_generation_cap_comes_from_the_source_not_the_reference(self):
        self.assertEqual(seq2seq.length_cap(["abc"]), 3 + 20)
        self.assertEqual(seq2seq.length_cap(["x" * 600]), 511)


class DefaultsTest(unittest.TestCase):
    def test_training_defaults_of_the_paper(self):
        a = seq2seq.build_parser().parse_args(["train", "--model", "byt5", "--train", "t", "--dev", "d", "--out", "o"])
        self.assertEqual((a.epochs, a.lr, a.warmup, a.rank, a.batch_size * a.accum, a.select_by), (10, 1e-4, 200, 256, 128, "cer"))
        self.assertFalse(a.draft)

    def test_testing_defaults(self):
        a = seq2seq.build_parser().parse_args(["test", "--adapter", "x"])
        self.assertEqual((a.beams, a.n), (5, 823))


class SpaceCerTest(unittest.TestCase):
    def test_space_positions_only(self):
        self.assertEqual(seq2seq.space_cer("de la", "de la"), 0)
        self.assertGreater(seq2seq.space_cer("de la", "dela"), 0)


if __name__ == "__main__":
    unittest.main()
