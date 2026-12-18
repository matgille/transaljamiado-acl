"""TSV reader shared by the training and test scripts (standard library only)."""


def has_arabic(text):
    return any("؀" <= c <= "ۿ" for c in text)


def one_line(text):
    """A model output on one TSV cell: tabs and every kind of line break (\\n, \\r, \\x0b, \\x1c, \\x85, U+2028 ...) become spaces
    (a generated text can contain them, an untrained byte model often does)."""
    return " ".join(text.replace("\t", " ").splitlines() or [""])


def read_tsv(path):
    """List of (source, target) pairs of ``source<TAB>target[<TAB>...]``.

    The first line is skipped only when it is a header (its first field has no Arabic-script letter):
    train/dev/test.tsv have no header, corpus_OOD.tsv has one.
    """
    pairs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if n == 0 and not has_arabic(parts[0]):
                continue
            if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                pairs.append((parts[0], parts[1]))
    return pairs
