import unicodedata as ud
import unittest

import _path  # noqa: F401
from aljamiagen import arabic_to_latin, latin_to_abjad
from aljamiagen.normalize import arabic_form, clean_latin, latin_form, mixed_form, remove_notes, strip_symbols


class FormsTest(unittest.TestCase):
    def test_latin_is_precomposed(self):
        self.assertEqual(latin_form("ḏe"), "ḏe")
        self.assertEqual(len(latin_form("ḏ")), 1)

    def test_latin_compatibility_characters(self):
        self.assertEqual(latin_form("ſeñor ﬁn"), "señor fin")
        self.assertEqual(latin_form("ª º"), "a o")

    def test_arabic_is_decomposed_in_canonical_order(self):
        self.assertEqual(arabic_form("بُّ"), "بُّ")   # damma before shadda
        self.assertEqual(arabic_form("ؤ"), "ؤ")                      # ؤ = و + hamza

    def test_arabic_form_leaves_latin_alone(self):
        self.assertEqual(arabic_form("ḏب"), "ḏب")
        self.assertEqual(mixed_form("ḏأ"), "ḏأ")

    def test_table_and_data_are_already_in_form(self):
        from aljamiagen.rules import load_rules
        for row in load_rules().rows:
            for column in ("Latin", "Abjad", "Regexp"):
                self.assertEqual(row[column], mixed_form(row[column]), (row["ordre"], column))

    def test_nfkc_leaves_the_table_unchanged(self):
        from aljamiagen.rules import load_rules
        for row in load_rules().rows:
            for column in ("Latin", "Regexp"):
                self.assertEqual(row[column], ud.normalize("NFC", row[column]), (row["ordre"], column))


class NotesTest(unittest.TestCase):
    def clean(self, text: str) -> str:
        return strip_symbols(remove_notes(text))

    def test_rubrics_are_removed_with_their_words(self):
        self.assertEqual(self.clean("uno\n¶ {RUB. Prosigue.}\ndos"), "uno\ndos")

    def test_multiline_note_and_stray_brace(self):
        self.assertEqual(self.clean("uno\n¶ {RUB. Amonesta alos q<ue> aman\nlas malas cosas.}}\ndos"), "uno\ndos")

    def test_every_kind_of_note(self):
        self.assertEqual(self.clean("{SG. a ij}\n[fol. 2v]\n{IN2.} TOdas {LAT. Sine lite} las cosas"), "TOdas las cosas")

    def test_unclosed_marker_loses_only_its_tag(self):
        text = "uno\n{CB1.\ndos tres\n¶ {RUB. Fin.}\ncuatro"
        self.assertEqual(self.clean(text), "uno\ndos tres\ncuatro")

    def test_square_brackets_inside_words_are_not_notes(self):
        self.assertEqual(self.clean("pro[po]sito"), "proposito")


class StripSymbolsTest(unittest.TestCase):
    def test_signs_are_removed_and_letters_kept(self):
        self.assertEqual(strip_symbols("in( )sisto a(m)[t]ojos ca<n>to"), "in sisto amtojos canto")
        self.assertEqual(strip_symbols("¶ {RUB. Prosigue.}"), "RUB Prosigue")
        self.assertEqual(strip_symbols("ella & ami: 12 daños"), "ella ami daños")

    def test_hyphen_at_line_end_joins_the_word(self):
        self.assertEqual(strip_symbols("calor demasia-\ndo el inuierno"), "calor demasiado el inuierno")
        self.assertEqual(strip_symbols("te<m>po- \n  ral"), "temporal")

    def test_inner_hyphen_is_just_dropped(self):
        self.assertEqual(strip_symbols("co-mie<n>ça"), "comiença")

    def test_lines_are_kept_and_blank_lines_dropped(self):
        self.assertEqual(strip_symbols("uno.\n\n¶ dos\n[3]\ntres"), "uno\ndos\ntres")


class ForwardAndReverseTest(unittest.TestCase):
    def test_any_input_form_gives_the_same_output(self):
        decomposed = ud.normalize("NFD", "ḏīxo ṣalá ñu")
        composed = ud.normalize("NFC", "ḏīxo ṣalá ñu")
        self.assertEqual(latin_to_abjad(decomposed), latin_to_abjad(composed))

    def test_forward_output_is_arabic_nfd(self):
        out = latin_to_abjad("ḏīxo pues chico")
        self.assertEqual(out, arabic_form(out))

    def test_reverse_output_is_latin_nfkc(self):
        out = arabic_to_latin(ud.normalize("NFC", "ذِيسُ ذَا"))
        self.assertEqual(out, latin_form(out))
        self.assertEqual(arabic_to_latin(ud.normalize("NFC", "ذَا")), arabic_to_latin(ud.normalize("NFD", "ذَا")))

    def test_clean_latin_returns_nfkc(self):
        from aljamiagen.rules import load_rules
        known = load_rules().known
        self.assertEqual(clean_latin("D\u0331E", known), latin_form("d\u0331e"))
        self.assertEqual(clean_latin("\u1e0eE", known), latin_form("d\u0331e"))


if __name__ == "__main__":
    unittest.main()
