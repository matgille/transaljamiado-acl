import random
import re
import unittest
from unittest import mock

import _path  # noqa: F401
from aljamiagen import latin_to_abjad
from aljamiagen.augment import make_pair, passages
from aljamiagen.dev import read_dev
from aljamiagen.noise import noisify
from aljamiagen.normalize import clean_latin
from aljamiagen.rules import load_rules

SPEED = [line for line in open(_path.ROOT / "tests" / "data" / "speed.txt", encoding="utf-8").read().split("\n") if line.strip()]
MARKERS = re.compile("[-]")


class BaselineTest(unittest.TestCase):
    def test_all_options_off_is_the_baseline(self):
        known = load_rules().known
        for line in SPEED:
            self.assertEqual(make_pair(line), (clean_latin(line, known), latin_to_abjad(line)))


class EnrichTest(unittest.TestCase):
    PAIRS = [("ḏ", "ذ"), ("ḍ", "ض"), ("ṭ", "ط"), ("ḥ", "ح"), ("ḫ", "خ"), ("ṣ", "ص"), ("ẓ", "ظ"), ("ṯ", "ث")]
    AFFECTED = re.compile("[dḏḍtṭṯhḥḫiīoōuūaʿcqüyesṣzẓ]")      # letters the options may rewrite

    def sample(self, seed, **options):
        return [make_pair(line, seed=random.Random(seed * 1000 + i), **options) for i, line in enumerate(SPEED)]

    def test_only_the_scribal_letters_change(self):
        for (latin, _), line in zip(self.sample(1, enrich=True, arabize=True), SPEED):
            plain = clean_latin(line, load_rules().known)
            self.assertEqual(self.AFFECTED.sub("", latin), self.AFFECTED.sub("", plain))

    def test_each_letter_becomes_its_arabic_letter(self):
        pairs = self.sample(2, enrich=True, arabize=True)
        for latin_letter, arabic_letter in self.PAIRS:
            self.assertEqual(sum(l.count(latin_letter) for l, _ in pairs), sum(a.count(arabic_letter) for _, a in pairs), latin_letter)

    def test_rates(self):
        pairs = [p for seed in range(30) for p in self.sample(seed, enrich=True)]
        text = "\n".join(l for l, _ in pairs)
        d = text.count("ḏ") / (text.count("ḏ") + text.count("ḍ") + len(re.findall("d", text)))
        h = (text.count("ḥ") + text.count("ḫ")) / (text.count("ḥ") + text.count("ḫ") + len(re.findall("(?<!c)h", text)))
        self.assertAlmostEqual(d, 0.25 * 0.80 + 0.75 * 0.05, delta=0.06)       # scribe profile: 25 % "ذ" scribes
        self.assertAlmostEqual(h, 0.52, delta=0.06)                             # ḥ 30 % + ḫ 22 %

    def test_reproducible_and_global_state_untouched(self):
        random.seed(5)
        expected = random.random()
        random.seed(5)
        a = make_pair(SPEED[3], enrich=True, arabic=True, arabize=True, seed=9)
        self.assertEqual(random.random(), expected)
        self.assertEqual(a, make_pair(SPEED[3], enrich=True, arabic=True, arabize=True, seed=9))


class PassagesTest(unittest.TestCase):
    TEXT = "dixo dios que mahoma y moysen son profetas"

    def pair(self, seed, **kw):
        with mock.patch.dict(passages.RATES, {"dios_to_allah": 1.0, "eulogy_after_prophet": 1.0, "eulogy_after_allah": 1.0}):
            return make_pair(self.TEXT, arabic=True, seed=seed, **kw)

    def test_aligned_and_clean(self):
        for seed in range(40):
            latin, abjad = self.pair(seed)
            self.assertFalse(MARKERS.search(latin + abjad))
            self.assertEqual(latin.count("*") % 2, 0)
            self.assertIn("*", latin)
            self.assertNotRegex(abjad, "[a-z]")                      # no Latin letter left in the abjad

    def test_passage_abjad_is_in_the_abjad(self):
        text, found = passages.insert_passages(self.TEXT, random.Random(1), 0.0)
        self.assertTrue(found)
        _, abjad = passages.put_back(text, text, found)         # the text itself stands for the converted abjad
        for p in found:
            self.assertIn(p["abjad"], abjad)

    def test_bare_probability(self):
        with mock.patch.dict(passages.RATES, {"dios_to_allah": 1.0}):
            for bare_prob, expected in ((0.0, False), (1.0, True)):
                kinds = []
                for seed in range(20):
                    _, found = passages.insert_passages(self.TEXT, random.Random(seed), bare_prob)
                    kinds += [passages.is_bare({"abjad": p["abjad"]}) for p in found if p["kind"] in ("allah", "muhammad")]
                self.assertTrue(kinds)
                self.assertTrue(all(k == expected for k in kinds), bare_prob)

    def test_roman_particle_stays_outside_the_asterisks(self):
        self.assertEqual(passages.roman_outside("ḏe Muḥammad"), "ḏe *Muḥammad*")
        self.assertEqual(passages.roman_outside("Allah"), "*Allah*")

    def test_noisify_accepts_the_pair(self):
        results = [noisify(*(lambda p: (p[0], lambda _: p[1]))(self.pair(seed)), seed=seed) for seed in range(30)]
        self.assertTrue(any(r for r in results))
        for r in results:
            self.assertTrue(r is None or set(r) == {"osp", "abj"})


class DevDataTest(unittest.TestCase):
    def test_no_arabic_word_without_vowels_in_dev(self):
        """The check behind the default ``bare_arabic=0.1``: in the dev lines every Arabic word of 3+ letters carries harakat."""
        harakat = re.compile("[ً-ْٰ]")
        words = [w for source, _ in read_dev() for w in source.split() if len(re.findall("[ء-ي]", w)) >= 3]
        self.assertGreater(len(words), 150)
        self.assertEqual([w for w in words if not harakat.search(w)], [])


if __name__ == "__main__":
    unittest.main()
