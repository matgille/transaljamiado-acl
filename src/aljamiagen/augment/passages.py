"""Arabic passages inside the Spanish text: formulas, names with their eulogy, isolated terms.

They do not go through the rule table.  ``insert_passages`` replaces them by a one-character marker (private-use area) in the Latin;
after the table has converted the rest, the validated abjad goes into the abjad and ``*transliteration*`` into the Latin target, so
the pair is aligned by construction.  Sources: ``data/lexique_arabe.tsv`` (179 validated terms) and ``data/formules_arabes.tsv``
(20 formulas and eulogies, with the place where they are inserted).  Ported from ``inserer_arabe`` of the Transalja 2.2 generator.

Vowels: the dev data has none bare (0 of 190 Arabic words), and 168 of the 179 lexicon entries are vocalised.  A few entries exist in a bare
form with a consonantal transliteration (``الله`` / ``'Llh``, ``محمد`` / ``Mḥmd``); ``bare`` is the probability that an excerpt uses them
(chosen once per excerpt, as one scribe either vocalises or does not).  No transliteration is invented: a kind with no bare variant stays vocalised.
"""
import csv
import random
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
HARAKAT = re.compile("[ً-ْ]")          # fatha ... sukun, shadda, tanwin (the dagger alef alone is not a vowel mark here)

# --- every number of this module is here -------------------------------------------------------------------------------
RATES = {
    "opening_formula": 0.05,        # basmala, taṣliya ... at the start of the excerpt
    "dios_to_allah": 0.30,          # dios -> Allah
    "muhammad": 1.0,                # Mahoma, Mahomat -> Muḥammad (always; below 1 only for the ablation)
    "eulogy_after_allah": 0.50,
    "eulogy_after_muhammad": 0.80,  # Mahoma, Mahomat -> Muḥammad is always done
    "eulogy_after_prophet": 0.15,
    "isolated_term": 0.10,          # one term of the lexicon inserted anywhere
}
PROPHETS = r"moysen|moyses|abraham|ibrahim|noe|jesu|ihesu|david|salomon|ysaac|jacob|josep|joseph"
GLUED_ROMAN_WORDS = {"de", "ḏe", "del", "ḏel", "el", "en", "por", "que", "qu'ell", "y", "a", "ye", "su", "fue", "da", "fizo", "e", "los"}


def _read(name: str) -> list:
    with open(DATA / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


LEXICON = _read("lexique_arabe.tsv")           # abjad, type, translitteration, occurrences
FORMULAS = _read("formules_arabes.tsv")        # abjad, emplacement, translitteration
is_bare = lambda entry: not HARAKAT.search(entry["abjad"])


def pick(entries: list, rng: random.Random, bare: bool) -> dict:
    """An entry weighted by its occurrences; a bare one if ``bare`` and there is one, else a vocalised one."""
    wanted = [e for e in entries if is_bare(e) == bare] or entries
    return rng.choices(wanted, weights=[float(e.get("occurrences") or 1) for e in wanted])[0]


def roman_outside(transliteration: str) -> str:
    """The transliteration with asterisks around the Arabic part only (a glued Roman word stays outside: de *Muḥammad*)."""
    words = transliteration.split(" ")
    first = 0
    while first < len(words) and words[first].lower() in GLUED_ROMAN_WORDS:
        first += 1
    if first == len(words):
        return transliteration
    return " ".join(words[:first] + ["*" + " ".join(words[first:]) + "*"])


def insert_passages(text: str, rng: random.Random, bare_prob: float = 0.1) -> tuple:
    """Latin with markers and the list of passages ``{"abjad", "translit", "kind"}`` (marker k = chr(0xE000 + k))."""
    passages = []
    bare = rng.random() < bare_prob                                   # one style per excerpt

    def marker(entry, kind):
        passages.append({"abjad": entry["abjad"], "translit": entry["translitteration"], "kind": kind})
        return chr(0xE000 + len(passages) - 1)

    allah = [e for e in LEXICON if re.fullmatch(r"'?(Allah|Llah|Allahu|Llahi|Llh)", e["translitteration"])]
    muhammad = [e for e in LEXICON if e["translitteration"].startswith(("Muḥ", "Mḥ"))]
    eulogies = lambda place: [e for e in FORMULAS if e["emplacement"] == place]

    def dios(match):
        if rng.random() >= RATES["dios_to_allah"]:
            return match.group(0)
        out = [marker(pick(allah, rng, bare), "allah")]
        if rng.random() < RATES["eulogy_after_allah"]:
            out.append(marker(pick(eulogies("allah"), rng, bare), "eulogy"))
        return " ".join(out)

    def mahoma(match):
        if RATES["muhammad"] < 1 and rng.random() >= RATES["muhammad"]:     # no draw at the default rate: same streams as before
            return match.group(0)
        out = [marker(pick(muhammad, rng, bare), "muhammad")]
        if rng.random() < RATES["eulogy_after_muhammad"]:
            out.append(marker(pick(eulogies("muhammad"), rng, bare), "eulogy"))
        return " ".join(out)

    def prophet(match):
        if rng.random() >= RATES["eulogy_after_prophet"]:
            return match.group(0)
        return match.group(0) + " " + marker(pick(eulogies("prophete"), rng, bare), "eulogy")

    word = lambda alternatives: r"(?<![^\W\d_])(?:" + alternatives + r")(?![^\W\d_])"
    text = re.sub(word("[dḏḍ]ios"), dios, text)
    text = re.sub(word("maho(?:ma|mat|med|mad)"), mahoma, text)
    text = re.sub(word(PROPHETS), prophet, text)
    words = text.split(" ")
    if rng.random() < RATES["isolated_term"] and words:
        terms = [e for e in LEXICON if e["type"] in ("terme", "nom propre", "collé à un mot roman")]
        words.insert(rng.randrange(len(words) + 1), marker(pick(terms, rng, bare), "term"))
    if rng.random() < RATES["opening_formula"]:
        words.insert(0, marker(pick(eulogies("tete"), rng, bare), "formula"))
    return " ".join(w for w in words if w), passages


def put_back(latin: str, abjad: str, passages: list) -> tuple:
    """Replace the markers: ``*transliteration*`` in the Latin target, the validated abjad in the abjad."""
    for k, passage in enumerate(passages):
        latin = latin.replace(chr(0xE000 + k), roman_outside(passage["translit"]))
        abjad = abjad.replace(chr(0xE000 + k), passage["abjad"])
    return re.sub(r"\*\s+\*", " ", latin), abjad
