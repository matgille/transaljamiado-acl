"""Rule-based Arabic script (aljamiado) -> Latin transliteration.

The reverse of :mod:`aljamiagen.transliterate`.  The text is cut into *units* (one base character with its
combining marks); each unit is read with the tables below, using its neighbours for the context rules.

    LETTERS          consonant letter -> Latin, read off the one-letter rows of the v2 table (``letter_table``)
    SHADDA_LETTERS   consonants that change with a shadda (بّ = p, شّ = x, جّ = ch ...)
    VOWELS           vowel mark -> Latin vowel
    seats            ا ي و ء ى carry or lengthen a vowel; they are read by ``_seat``

Everything is deterministic.  The input is read as NFD Arabic, the Latin output is NFKC (ḏ is one
character).  Spaces of the input are kept (the CER ignores them).
"""
import unicodedata as ud

from ..normalize import arabic_form, mixed_form
from ..rules import RuleSet, load_rules

FATHA, DAMMA, KASRA, SHADDA, SUKUN = "َ", "ُ", "ِ", "ّ", "ْ"
VOWELS = {FATHA: "a", DAMMA: "o", KASRA: "i"}

SHADDA_LETTERS = {"ب": "p", "ج": "ch", "ش": "x", "ر": "rr", "ك": "c", "ل": "ll", "ن": "nn"}
ALIF, WAW, YA, HAMZA, MAQSURA = "ا", "و", "ي", "ء", "ى"
SEATS = {ALIF, WAW, YA, HAMZA, MAQSURA}
EMPHATIC = set("صضطظحخع")                                  # َا after these is the Arabic long ā
IGNORED = set("؞،؟ـࡲ")
# Consonant + ر clusters of the v2 table (bra, cre, ...), written without the vowel of the first letter:
# كَار + َا = cre (long form, َا) and غَرَ = gra (short form, only for the frequent g/f/p + r).
CLUSTER_LONG = set("بتدذطضڢغك")
CLUSTER_SHORT = {"غ", "ڢ", "ب"}
LIQUID = "ر"
FRONT = ("e", "i")                # vowels before which c/g/ç are soft or need a silent u


def letter_table(rules: RuleSet | None = None) -> dict:
    """{Arabic letter: Latin letter} from the context-free one-letter rows of the v2 table.

    A row qualifies when its Abjad is one bare letter and its regexp is the literal Latin letter, with no
    lookaround.  When several qualify (ش ← s, x; ب ← b, v; ك ← c, k) the alphabetically first letter wins.
    (Using the whole inverted table as an n-gram layer did not improve the CER, so only letters are used.)
    """
    table: dict = {}
    for row in (rules or load_rules()).rows:
        abjad, latin = row["Abjad"].strip(), row["Latin"]
        if len(abjad) == 1 and not ud.combining(abjad) and "\u0600" <= abjad <= "\u06ff" \
                and len(latin) == 1 and row["Regexp"] == latin and (abjad not in table or latin < table[abjad]):
            table[abjad] = latin
    return table


LETTERS = {c: latin for c, latin in letter_table().items() if c not in SEATS}   # the consonants


class Unit:
    """One base character with its marks."""
    __slots__ = ("char", "marks")

    def __init__(self, char: str):
        self.char, self.marks = char, []

    @property
    def vowel(self) -> str:
        return next((VOWELS[m] for m in self.marks if m in VOWELS), "")

    @property
    def doubled(self) -> bool:
        return SHADDA in self.marks

    @property
    def bare(self) -> bool:
        """No vowel mark: a seat with nothing to carry (or an unwritten vowel)."""
        return not self.vowel


def _units(text: str) -> list:
    units = []
    for char in arabic_form(text):
        if ud.combining(char) and units:
            units[-1].marks.append(char)
        elif char not in IGNORED:
            units.append(Unit(char))
    return units


def arabic_to_latin(arabic: str) -> str:
    """Convert aljamiado (Arabic script) to a Latin transliteration, line by line."""
    return mixed_form("\n".join(_line(line) for line in arabic.split("\n")))


def _line(line: str) -> str:
    units = _units(line)
    out, i = [], 0
    while i < len(units):
        text, used = _read(units, i)
        out.append(text)
        i += used
    return "".join(out)


def _next(units: list, i: int):
    return units[i + 1] if i + 1 < len(units) else None


def _previous(units: list, i: int):
    return units[i - 1] if i > 0 else None


def _is(unit, char: str) -> bool:
    return unit is not None and unit.char == char and unit.bare


def _vowel(units: list, i: int) -> tuple:
    """Latin vowel written by the marks of ``units[i]`` plus a following bare seat, and the units used."""
    unit, following = units[i], _next(units, i)
    vowel = unit.vowel
    if vowel == "a" and _is(following, ALIF):
        return ("ā" if unit.char in EMPHATIC else "e"), 2      # َا
    if vowel == "a" and _is(following, MAQSURA):
        return "á", 2                                          # َى
    if vowel == "i" and _is(following, YA):
        return "ī", 2                                          # ِي
    if vowel == "o" and _is(following, WAW):
        return "ū", 2                                          # ُو
    return vowel, 1


def _read(units: list, i: int) -> tuple:
    """Latin for the unit at ``i`` and how many units were consumed."""
    char = units[i].char
    if char in LETTERS:
        return _consonant(units, i)
    if char in SEATS:
        return _seat(units, i)
    return char, 1


def _consonant(units: list, i: int) -> tuple:
    unit, following = units[i], _next(units, i)
    base = SHADDA_LETTERS.get(unit.char, LETTERS[unit.char]) if unit.doubled else LETTERS[unit.char]
    if unit.doubled and unit.char not in SHADDA_LETTERS:
        base *= 2
    vowel, used = _vowel(units, i)
    if vowel == "o" and following and following.char == WAW and not following.bare:
        vowel = "u"                                            # ُوَا = ue, ُوَ = ua
    if unit.char == "ش" and vowel == "o" and _is_su(units, i):
        vowel = "u"                                            # su
    if unit.char == "ه" and not unit.marks and _word_end(units, i):
        base = ""                                              # final ه without mark is silent
    if _cluster(units, i, vowel):
        vowel = ""
    if unit.char == "ك" and vowel in FRONT and not unit.doubled:
        base = "qu"
    return base + vowel, used


def _cluster(units: list, i: int, vowel: str) -> bool:
    """The vowel of ``units[i]`` is the helper vowel of a cluster: كَار + َا = cre, غَرَ = gra."""
    if vowel == "e":
        letters, nxt = CLUSTER_LONG, i + 2
    elif vowel == "a":
        letters, nxt = CLUSTER_SHORT, i + 1
    else:
        return False
    liquid = units[nxt] if nxt < len(units) else None
    return units[i].char in letters and liquid is not None and liquid.char == LIQUID and not liquid.bare


def _seat(units: list, i: int) -> tuple:
    unit, previous = units[i], _previous(units, i)
    vowel, used = _vowel(units, i)
    if unit.char == ALIF:
        if vowel == "i" and (_alone(units, i) or _article_follows(units, i) or _after_closed_word(units, i)):
            return "y", 1                                      # اِ = y: alone, before the article, after a closed word
        return ("u" if vowel == "o" else vowel), used
    if unit.char == HAMZA:
        return vowel, used
    if unit.char == YA:
        if unit.bare:
            return ("y" if SUKUN in unit.marks else "i"), 1
        return (vowel if previous and previous.vowel == "i" else "y" + vowel), used
    if unit.char == WAW:
        if unit.bare:
            return "u", 1
        return (vowel if previous and previous.vowel == "o" else "w" + vowel), used
    return "á", 1                                              # alif maqsura


def _word_start(units: list, i: int) -> bool:
    return i == 0 or units[i - 1].char == " "


def _word_end(units: list, i: int) -> bool:
    """``units[i]`` is the last unit of its word."""
    return i + 1 >= len(units) or units[i + 1].char == " "


def _alone(units: list, i: int) -> bool:
    """The unit forms a word on its own."""
    return _word_start(units, i) and _word_end(units, i)


def _article_follows(units: list, i: int) -> bool:
    """اِ at the start of a word followed by ل with a/o: y la, y los."""
    nxt = _next(units, i)
    return _word_start(units, i) and nxt is not None and nxt.char == "ل" and nxt.vowel in ("a", "o")


def _is_su(units: list, i: int) -> bool:
    """``units[i]`` is the ش of the one-letter words شُ (su) and شُشْ (sus)."""
    if not _word_start(units, i):
        return False
    if _word_end(units, i):
        return True
    following = _next(units, i)
    return following.char == "ش" and following.bare and _word_end(units, i + 1)


def _after_closed_word(units: list, i: int) -> bool:
    """The previous unit carries a sukūn: a word ending in a consonant, so اِ starts the next word (… olor y fue)."""
    previous = _previous(units, i)
    return previous is not None and SUKUN in previous.marks
