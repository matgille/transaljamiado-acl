"""Unicode forms and input cleaning.

Two scripts, two forms:

* **Latin is NFKC** (precomposed: ``ḏ`` is one character).  NFKC rather than plain NFC because editions of
  old texts carry compatibility characters (ſ, ﬁ, ª, º, full-width letters) that should read as the
  letters they stand for; the rule table and the dev data contain none, so for them it equals NFC.
* **Arabic is NFD**: harakat, shadda and sukūn are separate characters in their canonical order, and
  hamza-carrying letters are split (ؤ = و + hamza).  Only Arabic runs are decomposed, so a Latin letter
  mixed into an Arabic string stays precomposed.
"""
import re
import unicodedata as ud

# characters that carry no sound: editorial asterisks (``*Mahalab*``), hyphens, brackets, digits...
SILENT = frozenset("*-()[]_0123456789")

ARABIC_RUN = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]+")


def latin_form(text: str) -> str:
    """Latin text in NFKC."""
    return ud.normalize("NFKC", text)


def arabic_form(text: str) -> str:
    """Arabic runs of ``text`` in NFD; everything else is left alone."""
    return ARABIC_RUN.sub(lambda match: ud.normalize("NFD", match.group()), text)


def mixed_form(text: str) -> str:
    """Latin NFKC and Arabic NFD in one string (table cells, pipeline text, outputs)."""
    return arabic_form(latin_form(text))


NOTE = re.compile(r"\{[A-Z]+\d*\.[^{}]*\}|\[fol\.[^\]]*\]")     # {RUB. ...} {SG. ...} {LAT. ...} {IN2.} [fol. 2v]
NOTE_OPENER = re.compile(r"\{[A-Z]+\d*\.?")                             # an unclosed marker such as {CB1.


def remove_notes(text: str) -> str:
    """Drop the editorial notes with their words: rubrics ``{RUB. …}``, signatures ``{SG. …}``, Latin quotations
    ``{LAT. …}``, initial markers ``{IN2.}`` and folio marks ``[fol. 2v]``.  Notes may span lines.

    A marker that is never closed (``{CB1.`` = column break) loses only its tag, not the text after it.
    """
    return NOTE_OPENER.sub("", NOTE.sub("", text))


HYPHEN_BREAK = re.compile(r"-[ \t]*\n[ \t]*")


def strip_symbols(text: str) -> str:
    """Keep letters (any accent), spaces and line breaks; drop every other sign (markup, punctuation, numerals).

    ``a(m)[t]ojos`` -> ``amtojos`` and ``<n>`` -> ``n``: editorial brackets go, the letters inside stay.
    A word split by a hyphen at the end of a line is joined (``demasia-`` / ``do`` -> ``demasiado``).
    """
    text = HYPHEN_BREAK.sub("", text)
    kept = "".join(c if (c.isalpha() or c == "\n" or c.isspace()) else " " if c in "&¶" else "" for c in latin_form(text))
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in kept.split("\n"))
    return "\n".join(line for line in lines if line)


def clean_latin(text: str, known: frozenset = frozenset()) -> str:
    """Lower-case one line, drop silent characters, fold the characters the rule table does not know.

    ``known`` is the set of non-ASCII characters the table mentions (ḏ ç ṭ ī ...); they are kept,
    every other accented letter is reduced to its base letter (ā -> a, š -> s, á -> a).
    """
    text = latin_form(text).lower().replace("’", "'")
    text = "".join(fold_char(c, known) for c in text if c not in SILENT)
    return latin_form(re.sub(r"[ \t]+", " ", text).strip())


def fold_char(char: str, known: frozenset) -> str:
    """Base letter of ``char`` if the table does not know it, else ``char`` itself."""
    if ord(char) < 128 or char in known:
        return char
    return ud.normalize("NFC", "".join(c for c in ud.normalize("NFD", char) if not ud.combining(c)))
