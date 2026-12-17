"""TSV reader shared by the training and test scripts (standard library only)."""


def has_arabic(text):
    return any("؀" <= c <= "ۿ" for c in text)


def one_line(text):
    """A model output on one TSV cell: line breaks and tabs become spaces (a generated text can contain them)."""
    return " ".join(text.replace("\t", " ").split("\n"))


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
