"""The cost of a wrong letter: the parts add up to the CER of the table."""
import unittest

import _path  # noqa: F401
from transaljam import letter_cost, paths
from transaljam.data import read_tsv
from transaljam.score import read_systems, score, system_hypotheses


class LetterCostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = read_tsv(paths.GROUND_TRUTH)
        cls.refs = [t for _, t in cls.pairs]
        cls.systems = {s["id"]: s for s in read_systems()}

    def report(self, system_id, diacritics=False):
        return score(system_hypotheses(self.systems[system_id], False, self.pairs), self.refs, diacritics)

    def test_costs_add_up_to_the_cer(self):
        for system_id in ("rulebase", "byt5_dual_augmented", "claude_opus_5_5"):
            for diacritics in (False, True):
                report = self.report(system_id, diacritics)
                rows, total, edits = letter_cost.costs(report)
                self.assertAlmostEqual(sum(r["cost_cer_points"] for r in rows), 100 * report["cer"], places=6, msg=system_id)
                self.assertAlmostEqual(sum(r["share_of_edits"] for r in rows), 1.0, places=6)
                self.assertEqual(sum(r["errors"] for r in rows), edits)

    def test_known_values_of_the_dual_byt5(self):
        rows, total, edits = letter_cost.costs(self.report("byt5_dual_augmented"))
        self.assertEqual((total, edits), (30102, 1472))                # the 158 hyphens at the end of the lines are not scored
        by = {r["letter"]: r for r in rows}
        self.assertEqual(by["u"]["most_common_error"], "o x187")             # u written o: the commonest wrong letter
        self.assertAlmostEqual(by["(inserted)"]["cost_cer_points"], 100 * 460 / 30102, places=6)
        self.assertNotIn("-", by)                                           # no line-end hyphen is scored: the row is gone

    def test_marks_are_letters_only_with_diacritics(self):
        plain, _, _ = letter_cost.costs(self.report("byt5_dual_augmented", False))
        marked, _, _ = letter_cost.costs(self.report("byt5_dual_augmented", True))
        self.assertFalse([r for r in plain if r["kind"] == "mark"])
        self.assertTrue([r for r in marked if r["kind"] == "mark" and r["errors"]])


if __name__ == "__main__":
    unittest.main()
