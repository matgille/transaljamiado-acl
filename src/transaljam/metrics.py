"""Character error rate used as the dev metric (standard library only).

Both strings are lower-cased, put in NFD, stripped of every combining mark (harakat, macrons, dots, cedillas,
accents) and of apostrophes and spaces, then compared with the Levenshtein distance.  The hyphens at the end of a line (a word broken
over two lines) are not scored, in the reference or in the hypothesis (``strip_line_end``; ``line_end_hyphens_kept()`` restores the
earlier scoring).  Latin that the edition
quotes from Arabic between ``*`` is not scored (``masked_edits``): the alignment is computed on the whole
line and only the edits that touch a reference character outside ``*...*`` count.
"""
import contextlib
import unicodedata as ud

DROPPED = set("'’")
LINE_END_HYPHENS = "-‐‑"          # hyphen-minus, U+2010, U+2011

_KEEP_MARKS = False
_KEEP_HYPHENS = False


def combining(char):
    """Combining class of ``char``, or 0 while ``marks_kept()`` is active (diacritics then count as characters)."""
    return 0 if _KEEP_MARKS else ud.combining(char)


@contextlib.contextmanager
def marks_kept():
    """Score with diacritics: ``with marks_kept(): detailed_report(pairs)`` keeps the combining marks of both sides."""
    global _KEEP_MARKS
    previous, _KEEP_MARKS = _KEEP_MARKS, True
    try:
        yield
    finally:
        _KEEP_MARKS = previous


@contextlib.contextmanager
def line_end_hyphens_kept():
    """Score as before the rule on line-end hyphens: ``with line_end_hyphens_kept(): detailed_report(pairs)``."""
    global _KEEP_HYPHENS
    previous, _KEEP_HYPHENS = _KEEP_HYPHENS, True
    try:
        yield
    finally:
        _KEEP_HYPHENS = previous


def strip_line_end(text, flags):
    """``text`` and ``flags`` without the hyphens (and the spaces around them) at the end of the line: a word broken over two
    lines is not scored.  Hyphens inside the line are kept."""
    end = len(text)
    while not _KEEP_HYPHENS and end and (text[end - 1] in LINE_END_HYPHENS or text[end - 1].isspace()):
        end -= 1
    return text[:end], flags[:end]


def arabic_flags(text):
    """One flag per character: True inside ``*...*``.  A span can run over a line break; when the number of
    ``*`` is odd, the first one closes a span if it ends a word (``him* fijo``) and opens one otherwise."""
    first = text.find("*")
    inside = first > 0 and text.count("*") % 2 == 1 and text[first - 1] != " " and text[first + 1:first + 2] in ("", " ")
    flags = []
    for char in text:
        if char == "*":
            inside = not inside
            flags.append(True)
        else:
            flags.append(inside)
    return flags


def prepare(text, flags=None):
    """(characters, flags) of the text as compared: lower, NFD, no marks / spaces / apostrophes / ``*``."""
    text = text.lower()
    flags = flags if flags is not None else [False] * len(text)
    text, flags = strip_line_end(text, flags)
    chars, masked = [], []
    for char, flag in zip(text, flags):
        if char == "*":
            continue
        for part in ud.normalize("NFD", char):
            if part.isspace() or part in DROPPED or combining(part):
                continue
            chars.append(part)
            masked.append(flag)
    return "".join(chars), masked


def masked_edits(hypothesis, reference):
    """(edits, scored reference length) of ``hypothesis`` against ``reference``, Arabic ``*...*`` not scored."""
    ref, masked = prepare(reference, arabic_flags(reference.lower()))
    hyp, _ = prepare(hypothesis)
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
        else:                                  # a hypothesis character with no reference counterpart
            edits += not (n > 0 and (i == 0 or masked[i - 1]) and (i == n or masked[i]))
            j -= 1
    return edits, n - sum(masked)


def corpus_cer(pairs):
    """Micro CER over (hypothesis, reference) pairs: total edits / total scored reference characters."""
    edits = total = 0
    for hypothesis, reference in pairs:
        e, n = masked_edits(hypothesis, reference)
        edits, total = edits + e, total + n
    return edits / max(1, total)


# ---------------------------------------------------------------------------------------------------------------------
# Detailed report on the same normalisation: WER, space error rate, character confusion matrix.
# ---------------------------------------------------------------------------------------------------------------------
from collections import Counter

EPS = "ε"          # "no character": the row / column of insertions / deletions in the confusion matrix


def align(ref, hyp):
    """Levenshtein alignment as a list of (i, j, k): reference index or None, hypothesis index or None, and k the number of
    reference items consumed before this operation (to place insertions)."""
    n, m = len(ref), len(hyp)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((i - 1, j - 1, i - 1))
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            ops.append((i - 1, None, i - 1))
            i -= 1
        else:
            ops.append((None, j - 1, i))
            j -= 1
    return ops[::-1]


def scored(op, ref_masked):
    """False for the operations that only touch Arabic ``*...*`` (same rule as ``masked_edits``)."""
    i, _, k = op
    if i is not None:
        return not ref_masked[i]
    n = len(ref_masked)
    return not (n > 0 and (k == 0 or ref_masked[k - 1]) and (k == n or ref_masked[k]))


def prepare_spaced(text, flags=None):
    """Like ``prepare`` but word boundaries are kept: one space between words (characters, flags)."""
    text = text.lower()
    flags = flags if flags is not None else [False] * len(text)
    text, flags = strip_line_end(text, flags)
    chars, masked = [], []
    for char, flag in zip(text, flags):
        if char == "*":
            continue
        for part in ud.normalize("NFD", char):
            if part in DROPPED or combining(part):
                continue
            if part.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    masked.append(flag)
                continue
            chars.append(part)
            masked.append(flag)
    while chars and chars[-1] == " ":
        chars.pop()
        masked.pop()
    return "".join(chars), masked


def words_of(chars, masked):
    """Words of a spaced string and, for each, whether it is entirely inside ``*...*``."""
    words, flags, start = [], [], 0
    for k in range(len(chars) + 1):
        if k == len(chars) or chars[k] == " ":
            if k > start:
                words.append(chars[start:k])
                flags.append(all(masked[start:k]))
            start = k + 1
    return words, flags


def detailed_report(pairs):
    """Over (hypothesis, reference) pairs, with the dev-metric normalisation and *Arabic* not scored:

    cer          character error rate (identical to ``corpus_cer``)
    wer          word error rate: edits of the word alignment / reference words
    ser          space error rate: (missed + extra spaces) / reference spaces, spaces located by the character alignment
                 (``missed``: a reference space with no space in the hypothesis; ``extra``: a hypothesis space the reference lacks)
    confusion    Counter {(reference char, hypothesis char): n}, EPS for a deletion / insertion; correct characters included
    """
    char_edits = char_total = word_edits = word_total = spaces = missed = extra = 0
    confusion = Counter()
    for hypothesis, reference in pairs:
        ref, masked = prepare(reference, arabic_flags(reference.lower()))
        hyp, _ = prepare(hypothesis)
        for op in align(ref, hyp):
            if not scored(op, masked):
                continue
            i, j, _ = op
            a, b = (ref[i] if i is not None else EPS), (hyp[j] if j is not None else EPS)
            confusion[(a, b)] += 1
            char_edits += a != b
        char_total += len(ref) - sum(masked)

        sref, smasked = prepare_spaced(reference, arabic_flags(reference.lower()))
        shyp, _ = prepare_spaced(hypothesis)
        for op in align(sref, shyp):
            if not scored(op, smasked):
                continue
            i, j, _ = op
            a, b = (sref[i] if i is not None else None), (shyp[j] if j is not None else None)
            spaces += a == " "
            if a == " " and b != " ":
                missed += 1
            elif b == " " and a != " ":
                extra += 1

        rwords, rflags = words_of(sref, smasked)
        hwords, _ = words_of(shyp, [False] * len(shyp))
        for op in align(rwords, hwords):
            if scored(op, rflags):
                i, j, _ = op
                word_edits += (i is None) or (j is None) or rwords[i] != hwords[j]
        word_total += len(rwords) - sum(rflags)
    return {"cer": char_edits / max(1, char_total), "wer": word_edits / max(1, word_total),
            "ser": (missed + extra) / max(1, spaces), "missed": missed, "extra": extra, "spaces": spaces,
            "chars": char_total, "words": word_total, "confusion": confusion}


def write_confusion(confusion, path):
    """Confusion matrix as a TSV: one row per reference character, one column per hypothesis character (EPS = none)."""
    chars = sorted({c for pair in confusion for c in pair} - {EPS})
    columns = chars + [EPS]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("ref\\hyp\t" + "\t".join(columns) + "\n")
        for row in chars + [EPS]:
            handle.write(row + "\t" + "\t".join(str(confusion.get((row, col), 0) or "") for col in columns) + "\n")


def print_report(pairs, confusion_path=None, top=15):
    """Print WER, space error rate and the most frequent character confusions (also the matrix as a TSV if a path is given)."""
    r = detailed_report(pairs)
    print(f"   dev metric details: CER {r['cer']:.4f} | WER {r['wer']:.4f} ({r['words']} words) | "
          f"space error rate {r['ser']:.4f} (missed {r['missed']}, extra {r['extra']}, of {r['spaces']} spaces)")
    errors = Counter({k: v for k, v in r["confusion"].items() if k[0] != k[1]})
    seen = Counter()
    for (a, b), v in r["confusion"].items():
        seen[a] += v
    print(f"   {top} most frequent character errors (reference -> hypothesis, count, share of that reference character):")
    for (a, b), v in errors.most_common(top):
        print(f"     {a} -> {b}   {v:5d}   {v / max(1, seen[a]):6.1%}" if a != EPS else f"     (insertion) -> {b}   {v:5d}")
    if confusion_path:
        write_confusion(r["confusion"], confusion_path)
        print(f"   confusion matrix written to {confusion_path}")
    return r
