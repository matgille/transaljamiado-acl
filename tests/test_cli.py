import contextlib
import io
import unittest

import _path  # noqa: F401
from aljamiagen import __main__ as cli


class CliTest(unittest.TestCase):
    def test_cer_command_prints_both_directions(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["cer"])
        text = out.getvalue()
        self.assertIn("39 lines", text)
        self.assertIn("latin_to_abjad", text)
        self.assertIn("arabic_to_latin", text)


    def test_speed_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["speed"])
        text = out.getvalue()
        self.assertIn("per text", text)
        self.assertIn("round trip", text)
        self.assertIn("line by line", text)

    def test_speed_every_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["speed", "--lines"])
        self.assertGreater(out.getvalue().count("ms -> Arabic"), 50)


if __name__ == "__main__":
    unittest.main()
