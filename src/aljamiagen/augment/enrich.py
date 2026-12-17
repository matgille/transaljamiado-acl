"""Scribal letters in the Latin target (ḏ ḍ ṭ ṣ ẓ ṯ ḥ ḫ ʿa q qü ī ō ū).

The rule table already turns each of these letters into its Arabic letter (ḏ -> ذ, ṭ -> ط ...); what is missing in plain Spanish
is the letter itself.  ``enrich_latin`` writes it into the Latin, letter by letter, with the rates of ``RATES``; ``arabize``
adds a few Arabic-only letters (ṣ ṯ ẓ) for coverage.  Rates are drawn **per excerpt** from a scribe profile (``draw_profile``): one
copyist writes ذ for almost every *d*, another hardly ever.  Ported from the generator of Transalja 2.2 (``enrichir_latin``,
``tirer_profil``, ``arabiser``); the numbers are the ones of its README (calibrated on 11 manuscripts, floor 5 % / 2,000 examples per 100,000 excerpts).
"""
import random
import re

# --- every number of this module is here -------------------------------------------------------------------------------
RATES = {
    # profile (drawn once per excerpt)
    "dhal_scribe": 0.25,         # share of excerpts written by a "ذ" scribe ...
    "ḏ_dhal": 0.80, "ḏ": 0.05,   # ... who writes ḏ for 80 % of the d (5 % otherwise)
    "ḍ": 0.05, "ṭ": 0.05,        # d -> ḍ, t -> ṭ (almost absent in the ground truth: floor)
    "q": (0.05, 0.15),           # c -> q before a/o/u, c(u)e/i -> qü: rate drawn uniformly in this range per excerpt
    "ʿa_initial": (0.05, 0.10),  # initial a -> ʿa
    "ʿa_hiatus": 0.10,           # a after e/o -> ʿa
    "ḥ": 0.30, "ḫ": 0.22,        # h (not in ch) -> ḥ / ḫ; h is rare, hence the high rates
    "e_to_y": 0.90,              # copula e written y (10 % keep e, 15th-century texts)
    "ī_stressed": 0.25, "ī": 0.02,        # i -> ī: stressed vowel / elsewhere
    "ūō_stressed_scribe": 0.20,           # share of excerpts by a scribe who lengthens stressed o/u ...
    "ūō_stressed": 0.15, "ūō_stressed_other": 0.02,   # ... 15 % of the stressed o/u for him, 2 % otherwise
    "ūō": 0.01,                           # o/u -> ō/ū elsewhere
    # arabisation (letters that exist only in Arabic), per letter
    "arabize": {"s": 0.01, "t": 0.02, "z": 0.10},     # -> ṣ, ṯ (not before r), ẓ
}
ARABIZED = {"s": "ṣ", "t": "ṯ", "z": "ẓ"}
LETTER = r"[^\W\d_]"             # a letter: not a digit, not "_"


def draw_profile(rng: random.Random) -> dict:
    """Rates of one excerpt (one scribe)."""
    r = RATES
    dhal = rng.random() < r["dhal_scribe"]
    return {
        "ḏ": r["ḏ_dhal"] if dhal else r["ḏ"], "ḍ": r["ḍ"], "ṭ": r["ṭ"],
        "q": rng.uniform(*r["q"]), "ʿa": rng.uniform(*r["ʿa_initial"]),
        "ḥ": r["ḥ"], "ḫ": r["ḫ"], "e_to_y": r["e_to_y"],
        "ī_stressed": r["ī_stressed"], "ī": r["ī"],
        "ūō_stressed": r["ūō_stressed"] if rng.random() < r["ūō_stressed_scribe"] else r["ūō_stressed_other"],
        "ūō": r["ūō"],
    }


def stressed_positions(text: str) -> set:
    """Positions of the stressed vowels by the default Spanish rule (written accents have been removed): penultimate
    syllable if the word ends in a vowel, n or s, else the last; a monosyllable is stressed; a final i/u after a
    consonant is stressed (aquí, allí)."""
    positions = set()
    for word_match in re.finditer(LETTER + "+", text):
        word, start = word_match.group(0), word_match.start()
        word = re.sub(r"(?<=[qg])u(?=[eiī])", "w", word)               # silent u of qu / gu
        nuclei = []
        for run in re.finditer(r"[aeiouy]+", word):
            seg, at = run.group(0), run.start()
            if seg == "y" and (at == 0 or at + 1 < len(word) and word[at + 1] in "aeiou"):
                continue                                                  # consonant y
            k = 0
            for j in range(1, len(seg) + 1):                             # split a run between two strong vowels (hiatus)
                if j == len(seg) or (seg[j - 1] in "aeo" and seg[j] in "aeo"):
                    nuclei.append(range(at + k, at + j))
                    k = j
        if not nuclei:
            continue
        if len(nuclei) == 1:
            stressed = nuclei[0]
        elif re.search(r"[^aeiou][iu]$", word) or not re.search(r"[aeiouns]$", word):
            stressed = nuclei[-1]
        else:
            stressed = nuclei[-2]
        positions.update(start + p for p in stressed)
    return positions


def can_lengthen(text: str, i: int) -> bool:
    """i, o, u outside a diphthong: not before a vowel, not after one (except the silent u of qu/gu: aquī), not the u of qu/gu."""
    vowels = "aeiouīōūy"
    after = text[i + 1] if i + 1 < len(text) else " "
    if after in vowels:
        return False
    before = text[i - 1] if i else " "
    if text[i] == "u" and before in "qg":
        return False
    if before in vowels:
        return before == "u" and i >= 2 and text[i - 2] in "qg" and text[i] == "i"
    return True


def enrich_latin(text: str, profile: dict, rng: random.Random) -> str:
    """Write the scribal letters of ``profile`` into the Latin (one draw per letter)."""
    draw = lambda key: rng.random() < profile[key]
    text = re.sub(r"(?<!\S)e(?!\S)", lambda m: "y" if draw("e_to_y") else "e", text)    # copula e -> y
    stressed = stressed_positions(text)
    out, i = [], 0
    while i < len(text):
        char, before, after = text[i], (text[i - 1] if i else " "), text[i + 1:i + 3]
        if char == "d":
            r = rng.random()
            char = "ḏ" if r < profile["ḏ"] else ("ḍ" if r < profile["ḏ"] + profile["ḍ"] else "d")
        elif char == "t" and draw("ṭ"):
            char = "ṭ"
        elif char == "c" and re.match(r"u[ei]", after) and draw("q"):
            char, i = "qü", i + 1                                        # cuerpo -> qüerpo (ڧُوَ), distinct from que (ك)
        elif char == "c" and re.match(r"[ao]|u(?![eiyī])", after) and draw("q"):
            char = "q"                                                   # casa -> qasa
        elif char == "a" and not before.isalpha() and before != "ʿ" and draw("ʿa"):
            char = "ʿa"                                                  # initial a -> ع
        elif char == "a" and before in "eo" and rng.random() < RATES["ʿa_hiatus"]:
            char = "ʿa"                                                  # hiatus ea / oa
        elif char == "i" and can_lengthen(text, i):
            if rng.random() < (profile["ī_stressed"] if i in stressed else profile["ī"]):
                char = "ī"                                               # ي of prolongation
        elif char in "ou" and can_lengthen(text, i) and \
                rng.random() < (profile["ūō_stressed"] if i in stressed else profile["ūō"]):
            char = "ō" if char == "o" else "ū"                           # و of prolongation
        elif char == "h" and before != "c":
            r = rng.random()
            char = "ḥ" if r < profile["ḥ"] else ("ḫ" if r < profile["ḥ"] + profile["ḫ"] else "h")
        out.append(char)
        i += 1
    return "".join(out)


def arabize(text: str, rng: random.Random) -> str:
    """s -> ṣ, t -> ṯ, z -> ẓ at low rates, letter by letter (t before r is kept: the cluster rules read it)."""
    out = []
    for i, char in enumerate(text):
        if char in RATES["arabize"] and not (char == "t" and text[i + 1:i + 2] == "r") \
                and rng.random() < RATES["arabize"][char]:
            char = ARABIZED[char]
        out.append(char)
    return "".join(out)
