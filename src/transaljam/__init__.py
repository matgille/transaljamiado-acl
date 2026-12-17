"""Training, evaluation and result tables of *Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents*.

``aljamiagen`` (the rule table, the augmentation and the rule-based baseline) is a separate, standard-library-only package.
This package holds what needs more: ``seq2seq`` (ByT5 and mT5), ``rnn`` (the byte RNN), the metrics, and the result tables.
"""


def __getattr__(name):                         # ``from transaljam import Transliterator`` without importing torch at package import
    if name == "Transliterator":
        from .annotate import Transliterator
        return Transliterator
    raise AttributeError(name)
