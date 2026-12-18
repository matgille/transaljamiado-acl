import json
import re
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from aljamiagen.augment import ablation, enrich, passages
from aljamiagen.augment.ablation import KNOBS, make_line, rates, series, settings

SPEED = [line for line in open(_path.ROOT / "tests" / "data" / "speed.txt", encoding="utf-8").read().split("\n") if line.strip()]
LETTERS = {"dental": "ḏḍṭ", "length": "īōū", "ayn": "ʿ", "ha": "ḥḫ", "arabize": "ṣṯẓ"}
FULL = list(KNOBS)


def build(on, lines=SPEED, seed=1, split="train"):
    """The Latin targets and abjads of the lines of ``lines`` with the knobs ``on``."""
    with rates(on):
        made = [make_line(line, on, seed, split, i) for i, line in enumerate(lines)]
    return [m for m in made if m]


def latin(on, **kw):
    return "\n".join(t for _, t in build(on, **kw))


class SeriesTest(unittest.TestCase):
    def test_add_is_cumulative_up_to_the_full_augmentation(self):
        add = list(series("add").items())
        self.assertEqual(len(add), 10)
        self.assertEqual(add[0], ("add-00-baseline", ["glue", "harakat", "spacing"]))   # the baseline keeps the noise
        for (_, before), (_, after) in zip(add, add[1:]):
            self.assertTrue(set(before) < set(after))                                     # one group more at each step
        self.assertEqual(set(add[-1][1]), set(FULL))

    def test_drop_removes_one_group_of_the_full_augmentation(self):
        for name, on in series("drop").items():
            group = name.split("-", 1)[1]
            removed = set(FULL) - set(on)
            self.assertEqual(removed, set(ablation.GROUPS[group]), name)

    def test_all_has_unique_sets_and_unknown_series_fails(self):
        self.assertEqual(len(series("all")), len(series("add")) + len(series("drop")))
        with self.assertRaises(ValueError):
            series("none")
        with self.assertRaises(ValueError):
            settings(["nonsense"])

    def test_every_knob_is_documented_and_in_a_group(self):
        grouped = {k for knobs in ablation.GROUPS.values() for k in knobs}
        self.assertEqual(grouped, set(KNOBS))
        self.assertTrue(all(doc for _, _, doc in KNOBS.values()))


class RatesTest(unittest.TestCase):
    def test_rates_are_restored(self):
        before = ({k: v for k, v in enrich.RATES.items()}, dict(enrich.RATES["arabize"]), dict(passages.RATES))
        with rates([]):
            self.assertEqual(enrich.RATES["ḏ"], 0.0)
            self.assertEqual(enrich.RATES["arabize"]["z"], 0.0)
            self.assertEqual(passages.RATES["muhammad"], 0.0)
        self.assertEqual(before, ({k: v for k, v in enrich.RATES.items()}, dict(enrich.RATES["arabize"]), dict(passages.RATES)))

    def test_rates_are_restored_after_an_error(self):
        before = dict(passages.RATES)
        with self.assertRaises(RuntimeError):
            with rates([]):
                raise RuntimeError
        self.assertEqual(before, dict(passages.RATES))

    def test_the_default_muhammad_rate_is_one(self):
        self.assertEqual(passages.RATES["muhammad"], 1.0)


class KnobsTest(unittest.TestCase):
    NOISE = ["glue", "harakat", "spacing"]

    def test_baseline_has_no_special_letter_and_no_passage(self):
        text = latin(self.NOISE)
        self.assertFalse(any(c in text for c in "ḏḍṭṣṯẓḥḫʿīōū*"))
        self.assertIsNone(re.search("q(?!u)", text))                          # que, quando are plain Spanish: a q alone is the ق

    def test_each_group_writes_only_its_own_letters(self):
        for knob, letters in LETTERS.items():
            text = latin([knob, *self.NOISE])
            self.assertTrue(any(c in text for c in letters), knob)
            others = "".join(l for k, l in LETTERS.items() if k != knob)
            self.assertFalse(any(c in text for c in others), knob)
            self.assertNotIn("*", text)

    def test_qaf_and_copula(self):
        self.assertIn("q", latin(["qaf", *self.NOISE]).replace("qu", ""))
        lines = ["e dixo que si", "y e dixo e fizo"]
        self.assertIn(" y ", latin(["copula", *self.NOISE], lines=lines * 20))
        self.assertNotIn(" y ", latin(self.NOISE, lines=["e dixo e fizo"] * 20).replace("y dixo", ""))

    def test_the_passage_knobs(self):
        lines = ["dixo mahoma que dios es grande"] * 60
        self.assertNotIn("*", latin(self.NOISE, lines=lines))
        self.assertIn("*Muḥ", latin(["muhammad", *self.NOISE], lines=lines))
        self.assertNotIn("Muḥ", latin(["allah", *self.NOISE], lines=lines))
        self.assertIn("Allah", latin(["allah", *self.NOISE], lines=lines).replace("Llah", "Allah"))
        text = latin(["allah", "muhammad", "prophets", "terms", "formulas", *self.NOISE], lines=lines)
        self.assertGreater(text.count("*"), 60)

    def test_bare_arabic_only_with_the_bare_knob(self):
        lines = ["dixo mahoma que dios es grande"] * 200
        with_bare = latin(["muhammad", "bare", *self.NOISE], lines=lines)
        self.assertIn("*Mḥmd*", with_bare)
        self.assertNotIn("*Mḥmd*", latin(["muhammad", *self.NOISE], lines=lines))

    def test_noise_knobs(self):
        pairs = build([])                                                       # no noise at all
        aligned = [len(a.split()) == len(t.split()) for a, t in pairs]
        self.assertGreater(sum(aligned) / len(aligned), 0.95)                  # one abjad word per Latin word
        glued = build(["glue"])
        self.assertLess(sum(len(a.split()) < len(t.split()) for a, t in glued), len(glued))
        self.assertGreater(sum(len(a.split()) < len(t.split()) for a, t in glued), 0)
        marks = lambda pairs: sum(c in "ًٌٍَُِّْ" for a, _ in pairs for c in a)
        self.assertLess(marks(build(["harakat"])), marks(build([])))

    def test_a_set_differs_from_the_next_only_by_its_knob(self):
        """Same scribe, same draws: removing the vowel-length letters from ``dental + length`` gives ``dental`` line for line."""
        both = latin(["dental", "length", *self.NOISE]).split("\n")
        only = latin(["dental", *self.NOISE]).split("\n")
        shortened = [line.translate(str.maketrans("īōū", "iou")) for line in both]
        self.assertEqual(shortened, only)
        three = latin(["dental", "ayn", "ha", *self.NOISE]).split("\n")
        self.assertEqual([t.replace("ʿa", "a").replace("ḥ", "h").replace("ḫ", "h") for t in three], only)

    def test_same_seed_same_set_other_seed_other_set(self):
        a = build(FULL, seed=3)
        self.assertEqual(a, build(FULL, seed=3))
        self.assertNotEqual(a, build(FULL, seed=4))
        self.assertNotEqual(a, build(FULL, seed=3, split="dev"))


class BuildTest(unittest.TestCase):
    def test_build_writes_the_sets_a_manifest_and_a_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp, "src"), Path(tmp, "out")
            source.mkdir()
            for split in ablation.SPLITS:
                (source / f"{split}.tsv").write_text("".join(f"x\t{line}\n" for line in SPEED[:12]), encoding="utf-8")
            sets = {"base": ["glue", "harakat", "spacing"], "full": FULL}
            manifests = ablation.build(sets, source, out, seed=1, log=lambda m: None)
            for name in sets:
                for split in ablation.SPLITS:
                    lines = (out / name / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
                    self.assertTrue(lines and all(len(l.split("\t")) == 2 for l in lines))
                saved = json.loads((out / name / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["set"], name)
                self.assertEqual(set(saved["splits"]), set(ablation.SPLITS))
            table = out / "table.tsv"
            rows = ablation.stats(out, table)
            self.assertEqual({r["set"] for r in rows}, {"base", "full"})
            full = next(r for r in rows if r["set"] == "full")
            base = next(r for r in rows if r["set"] == "base")
            self.assertEqual(base["ḏ"], 0)
            self.assertGreaterEqual(full["ḏ"], 0)
            header = table.read_text(encoding="utf-8").split("\n")[0].split("\t")
            self.assertEqual(header[0], "set")
            self.assertIn("ḏ", header)
            self.assertEqual(manifests["full"]["knobs_on"], FULL)

    def test_the_cli_builds_a_custom_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp, "src"), Path(tmp, "out")
            source.mkdir()
            (source / "dev.tsv").write_text("".join(f"x\t{line}\n" for line in SPEED[:10]), encoding="utf-8")
            ablation.main(["build", "--source", str(source), "--out", str(out), "--name", "mine", "--on", "dental,glue",
                           "--splits", "dev"])
            self.assertTrue((out / "mine" / "dev.tsv").exists())
            self.assertEqual(json.loads((out / "mine" / "manifest.json").read_text(encoding="utf-8"))["knobs_on"], ["dental", "glue"])


if __name__ == "__main__":
    unittest.main()
