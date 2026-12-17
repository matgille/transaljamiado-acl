"""Character error rate (CER), usable for Arabic script and Latin script alike.

Both strings are put in NFD (so stacked marks have a canonical order), and spaces are ignored: in the
manuscript words are often run together, so word boundaries cannot be compared.  "Without diacritics"
removes every combining mark (Arabic harakat, shadda, sukūn... as well as Latin macrons, dots, cedillas).
"""
import re
import unicodedata as ud


APOSTROPHES = {ord(c): None for c in "'\u2019"}      # elision marks (d'este = deste) are not scored


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insertion, deletion, substitution = 1), two-row dynamic programme."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def strip_marks(text: str) -> str:
    """Remove all combining marks (works on NFD text; the input is normalised first)."""
    return "".join(c for c in ud.normalize("NFD", text) if not ud.combining(c))


def prepare(text: str, keep_diacritics: bool = True) -> str:
    """The form actually compared: NFD, optional mark removal, no whitespace."""
    text = ud.normalize("NFD", text)
    if not keep_diacritics:
        text = strip_marks(text)
    return re.sub(r"\s+", "", text.translate(APOSTROPHES))


def cer(hypothesis: str, reference: str, keep_diacritics: bool = True) -> float:
    """Character error rate of one pair: edits / reference length."""
    hypothesis, reference = prepare(hypothesis, keep_diacritics), prepare(reference, keep_diacritics)
    return levenshtein(hypothesis, reference) / max(1, len(reference))


def corpus_cer(pairs, keep_diacritics: bool = True) -> float:
    """Micro-average over (hypothesis, reference) pairs: total edits / total reference characters."""
    edits = total = 0
    for hypothesis, reference in pairs:
        hypothesis, reference = prepare(hypothesis, keep_diacritics), prepare(reference, keep_diacritics)
        edits += levenshtein(hypothesis, reference)
        total += len(reference)
    return edits / max(1, total)


def arabic_flags(text: str) -> list:
    """One flag per character of ``text``: True when it is Arabic quoted between ``*``.

    A span may run over a line break, so a line can hold an unmatched ``*``.  When the count is odd, the first ``*`` closes
    a span opened on the previous line if it ends a word (``hīm* fijo``) and opens one otherwise.
    """
    first = text.find("*")
    inside = first > 0 and text.count("*") % 2 == 1 and text[first - 1] != " " and text[first + 1:first + 2] in ("", " ")
    flags = []
    for char in text:
        if char == "*":
            inside = not inside
            flags.append(True)       # the sign itself is never counted (it is dropped by ``masked_chars``)
        else:
            flags.append(inside)
    return flags


def masked_chars(reference: str, keep_diacritics: bool = True) -> tuple:
    """The reference as ``prepare`` reads it (NFD, no spaces, ``*`` removed), with a flag per character: Arabic or not."""
    flags = arabic_flags(reference)
    chars, masked = [], []
    for char, flag in zip(reference, flags):
        if char == "*":
            continue
        for part in ud.normalize("NFD", char):
            if part.isspace() or part in "'\u2019" or (not keep_diacritics and ud.combining(part)):
                continue
            chars.append(part)
            masked.append(flag)
    return "".join(chars), masked


def masked_edits(hypothesis: str, reference: str, keep_diacritics: bool = True) -> tuple:
    """``(edits, length)`` of the hypothesis against a reference whose ``*...*`` Arabic is not scored.

    The strings are aligned in full; an edit counts only when it touches a reference character outside the Arabic (an
    insertion counts unless both reference neighbours are Arabic).  ``length`` is the number of reference characters
    outside the Arabic.
    """
    ref, masked = masked_chars(reference, keep_diacritics)
    hyp = prepare(hypothesis, keep_diacritics)
    n, m = len(ref), len(hyp)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    edits, i, j = 0, n, m
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            edits += (ref[i - 1] != hyp[j - 1]) and not masked[i - 1]
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            edits += not masked[i - 1]
            i -= 1
        else:                                         # insertion between reference characters i - 1 and i
            inside = (i == 0 or masked[i - 1]) and (i == n or masked[i]) and n > 0
            edits += not inside
            j -= 1
    return edits, n - sum(masked)


def corpus_cer_masked(pairs, keep_diacritics: bool = True) -> float:
    """Micro CER over (hypothesis, reference) pairs, ignoring the Arabic marked ``*...*`` in the references."""
    edits = total = 0
    for hypothesis, reference in pairs:
        e, n = masked_edits(hypothesis, reference, keep_diacritics)
        edits, total = edits + e, total + n
    return edits / max(1, total)
