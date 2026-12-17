"""The inference API and command line (``transaljam.annotate``): model resolution, input/output formats, dual-input detection."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import _path  # noqa: F401
from transaljam import annotate

try:
    import torch
except ImportError:                       # the standard-library CI job
    torch = None


class RegistryTest(unittest.TestCase):
    def test_twelve_models_in_three_repositories(self):
        rows = annotate.registry()
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["hf_repo"] for r in rows.values()}, {"transaljamiado-byt5", "transaljamiado-mt5", "transaljamiado-rnn"})
        self.assertEqual({r["variant"] for r in rows.values()}, {"original", "augmented", "original-dual", "augmented-dual"})
        self.assertEqual(len({(r["hf_repo"], r["variant"]) for r in rows.values()}), 12)

    def test_every_system_id_is_a_system_of_the_table(self):
        from transaljam import paths
        ids = {line.split("\t")[0] for line in (paths.SYSTEMS).read_text(encoding="utf-8").splitlines()[1:]}
        for row in annotate.registry().values():
            self.assertIn(row["system_id"], ids)

    def test_a_local_path_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(annotate.resolve(folder), Path(folder))

    def test_an_unknown_name_is_refused(self):
        with self.assertRaises(SystemExit):
            annotate.resolve("no-such-model")

    def test_checkpoint_of(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.assertIsNone(annotate.checkpoint_of(folder))              # an adapter directory
            (folder / "average.pt").write_bytes(b"")
            self.assertEqual(annotate.checkpoint_of(folder), folder / "average.pt")
            (folder / "best.pt").write_bytes(b"")
            self.assertEqual(annotate.checkpoint_of(folder), folder / "best.pt")


@unittest.skipUnless(torch, "needs torch")
class RnnApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transaljam.rnn.model import Seq2Seq
        cls.folder = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        for name, dual in (("single", False), ("dual", True)):
            Path(cls.folder.name, name).mkdir()
            torch.save(Seq2Seq(dual=dual).state_dict(), Path(cls.folder.name, name, "best.pt"))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def load(self, name, **kw):
        return annotate.Transliterator.from_pretrained(str(Path(self.folder.name, name)), device="cpu", **kw)

    def test_dual_input_is_detected_from_the_weights(self):
        self.assertFalse(self.load("single").dual)
        self.assertTrue(self.load("dual").dual)

    def test_one_line_out_per_line_in_and_empty_lines_stay_empty(self):
        for name in ("single", "dual"):
            out = self.load(name).transliterate(["اُنَ", "", "ذَا شَارْ", "   "], beams=1, batch=2)
            self.assertEqual(len(out), 4)
            self.assertEqual((out[1], out[3]), ("", ""))
            self.assertTrue(all(isinstance(x, str) for x in out))

    def test_int8_runs_and_is_smaller(self):
        full, small = self.load("single"), self.load("single", precision="int8")
        self.assertLess(small.size_bytes(), full.size_bytes() / 2)
        self.assertEqual(len(small.transliterate(["اُنَ"], beams=1)), 1)

    def test_bitsandbytes_is_refused_for_the_rnn(self):
        with self.assertRaises(ValueError):
            self.load("single", precision="nf4")

    def test_unknown_precision_is_refused(self):
        with self.assertRaises(ValueError):
            self.load("single", precision="fp8")

    def test_command_line_formats(self):
        path = Path(self.folder.name, "single")
        with tempfile.TemporaryDirectory() as work:
            source = Path(work, "in.tsv")
            source.write_text("abjad\tdoc\nاُنَ\td1\n\nذَا شَارْ\td2\n", encoding="utf-8")
            run = lambda *extra: self.capture(["--model", str(path), "--input", str(source), "--beams", "1", "--device", "cpu", *extra])
            tsv = run("--header").splitlines()
            self.assertEqual(tsv[0], "abjad\tdoc\tlatin")
            self.assertEqual(len(tsv), 4)
            self.assertTrue(tsv[1].startswith("اُنَ\td1\t"))
            self.assertEqual(run("--header", "--format", "latin").count("\n"), 3)
            self.assertIn('"source"', run("--header", "--format", "jsonl"))

    @staticmethod
    def capture(argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            annotate.main(argv)
        return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
