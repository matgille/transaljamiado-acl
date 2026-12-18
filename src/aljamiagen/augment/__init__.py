"""Augmentation of the Latin -> Arabic direction (all options off = the baseline).

    make_pair(latin)                                   # == (clean_latin(latin), latin_to_abjad(latin))
    make_pair(latin, enrich=True)                      # + scribal letters in the Latin target (ḏ ḍ ṭ ḥ ḫ ʿa q ī ō ū)
    make_pair(latin, arabic=True, bare_arabic=0.1)     # + Arabic passages, with their transliteration between *...*
    make_pair(latin, arabize=True)                     # + ṣ ṯ ẓ for coverage

The pair is ``(latin target, abjad)``.  Afterwards ``noise.noisify(latin_target, lambda _: abjad, seed=rng)`` adds the manuscript noise
(glued words, random harakat drop, space jitter) exactly as before.  Randomness comes only from ``seed`` (an int or a ``random.Random``).
"""
from ..noise import make_rng
from ..normalize import clean_latin
from ..rules import load_rules
from ..transliterate import latin_to_abjad
from .enrich import arabize as _arabize, draw_profile, enrich_latin
from .passages import insert_passages, put_back


def make_pair(latin: str, *, enrich: bool = False, arabic: bool = False, arabize: bool = False,
              bare_arabic: float = 0.1, seed=None, streams=None) -> tuple:
    """``(latin_target, abjad)`` of one line.

    enrich       scribal letters in the Latin, rates of ``enrich.RATES`` drawn per line (one scribe per line)
    arabic       Arabic passages (formulas, Allah, Muḥammad + eulogy, prophets, isolated terms), ``passages.RATES``
    bare_arabic  probability that the passages of a line are written without vowels (see ``passages``)
    arabize      s -> ṣ, t -> ṯ, z -> ẓ at low rates
    streams      optional ``name -> random.Random`` (names passages, enrich, arabize): one stream per component, so that switching one
                 off leaves the draws of the others untouched (see ``ablation``); without it ``seed`` is the one stream of all
    """
    rng = make_rng(seed)
    stream = streams or (lambda name: rng)
    text = clean_latin(latin, load_rules().known)
    passages = []
    if arabic:
        text, passages = insert_passages(text, stream("passages"), bare_arabic)       # before the enrichment: dios -> Allah first
    if enrich:
        text = enrich_latin(text, draw_profile(stream("enrich")), stream("enrich"))
    if arabize:
        text = _arabize(text, stream("arabize"))
    return put_back(text, latin_to_abjad(text), passages)
