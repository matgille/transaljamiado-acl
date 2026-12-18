"""Score every system of ``results/systems.tsv`` on the out-of-domain ground truth and write the results table.

    python -m transaljam score                   # prints the table
    python -m transaljam score --out results/tables/ood_table.tsv --latex results/tables/ood.tex
    python -m transaljam score --check           # fails if the shipped table differs (used by the tests)

Scoring: the dev metric of ``transaljam.metrics`` (lower case, no diacritics, spaces or apostrophes), with the Arabic
passages between ``*...*`` **scored** (the asterisks are dropped on both sides), once without and once with diacritics.
``purged`` rows score the systems that were run on a source without the letter ه (the ``--purge`` option).
"""
import argparse
import csv
import sys
from pathlib import Path

from . import metrics, paths
from .data import read_tsv

COLUMNS = ["model", "purged", "diacritics", "cer", "wer", "ser", "missed", "extra"]
GROUPS = [("baseline", "Rule-based (no training)"), ("original data", "Non-augmented data"),
          ("augmented", "Augmented data"), ("zero-shot", "Prompt with examples")]


def read_systems(path=paths.SYSTEMS):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_hypotheses(path, n):
    """The hypotheses of a ``line<TAB>latin`` file, one per reference line (a missing line is an empty hypothesis)."""
    with open(path, encoding="utf-8", newline="\n") as handle:                  # only \n ends a line: a stray \r is part of the text
        rows = [line.rstrip("\n").split("\t", 1) for line in handle][1:]
    found = {int(r[0]): (r[1] if len(r) > 1 else "") for r in rows}
    if len(found) != n:
        raise ValueError(f"{path}: {len(found)} hypotheses for {n} reference lines")
    return [found.get(i + 1, "") for i in range(n)]


def score(hypotheses, references, diacritics=False):
    """``detailed_report`` with the Arabic passages scored (asterisks removed on both sides)."""
    pairs = [(h.replace("*", ""), r.replace("*", "")) for h, r in zip(hypotheses, references)]
    if diacritics:
        with metrics.marks_kept():
            return metrics.detailed_report(pairs)
    return metrics.detailed_report(pairs)


def purge_letters(source, letters="ه"):
    """The source without the given letters (the letters only, not the marks after them), as ``rnn.test --purge``."""
    return "".join(c for c in source if c not in letters)


def system_hypotheses(system, purged, pairs, directory=paths.HYPOTHESES):
    """Hypotheses of one system on the (purged) source, or None when it was not run that way."""
    if system["id"] == "rulebase":                      # computed, not stored
        from aljamiagen.baselines.rulebase import arabic_to_latin
        return [arabic_to_latin(purge_letters(s) if purged else s) for s, _ in pairs]
    name = system["purged" if purged else "plain"]
    return read_hypotheses(Path(directory) / name, len(pairs)) if name else None


def build_table(systems=None, ground_truth=paths.GROUND_TRUTH, directory=paths.HYPOTHESES):
    pairs = read_tsv(ground_truth)
    references = [t for _, t in pairs]
    systems = systems or read_systems()
    rows = []
    for purged in (False, True):
        for diacritics in (False, True):
            for system in systems:
                hyps = system_hypotheses(system, purged, pairs, directory)
                if hyps is None:
                    continue
                r = score(hyps, references, diacritics)
                rows.append([system["label"], str(purged), str(diacritics), f"{r['cer']:.4f}", f"{r['wer']:.4f}",
                             f"{r['ser']:.4f}", str(r["missed"]), str(r["extra"])])
    return rows


def write_tsv(rows, path):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(COLUMNS) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n")


def latex(rows, systems):
    """The booktabs table of the paper: the paper systems, purged=False, in percent."""
    by_label = {(r[0], r[2]): r for r in rows if r[1] == "False"}
    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & CER & CER (diac.) & WER & Space err. \\"]
    for group, title in GROUPS:
        members = [s for s in systems if s["group"] == group and s["paper"] == "yes"]
        if not members:
            continue
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for s in members:
            plain, marks = by_label[(s["label"], "False")], by_label[(s["label"], "True")]
            cells = [100 * float(plain[3]), 100 * float(marks[3]), 100 * float(plain[4]), 100 * float(plain[5])]
            lines.append(f"{s['label']} & " + " & ".join(f"{c:.1f}" for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Out-of-domain test set (823 lines, starred passages scored, \textit{hah} kept). CER, WER and space "
              r"error rate in \%; CER (diac.) also counts diacritics.}", r"\label{tab:ood}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the table (TSV)")
    ap.add_argument("--latex", help="write the booktabs table of the paper")
    ap.add_argument("--check", action="store_true", help="exit 1 if the table differs from the shipped results/tables/ood_table.tsv")
    a = ap.parse_args(argv)
    systems = read_systems()
    rows = build_table(systems)
    if a.out:
        write_tsv(rows, a.out)
    if a.latex:
        Path(a.latex).write_text(latex(rows, systems), encoding="utf-8")
    if a.check:
        with open(paths.RESULTS / "tables" / "ood_table.tsv", encoding="utf-8") as handle:
            shipped = [l.rstrip("\n").split("\t") for l in handle][1:]
        if shipped != rows:
            print("the shipped ood_table.tsv differs from the recomputed table", file=sys.stderr)
            return 1
        print(f"ok: {len(rows)} rows identical to results/tables/ood_table.tsv")
        return 0
    if not (a.out or a.latex):
        print("\t".join(COLUMNS))
        for r in rows:
            print("\t".join(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
