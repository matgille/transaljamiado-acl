"""CER on the Arabic passages (``*...*``) and deviation from the aljamiado text of the same lines.

For every system it reports, with the dev-metric normalisation of ``transaljam.metrics`` (lower case, no diacritics,
spaces or apostrophes; the ``*`` themselves are dropped):

  no_arabic             CER on the lines without ``*``
  with_arabic           CER on the lines with ``*``, whole line (Arabic passages scored, as in the results table)
  arabic_only           CER on the characters inside ``*...*`` only
  rest_of_arabic_lines  CER on the characters outside ``*...*`` of those same lines ("aljamiado")
  arabic_minus_rest     arabic_only minus rest_of_arabic_lines, in points: how much harder the Arabic passages are

    python -m transaljam arabic-report                      # the systems of the paper table
    python -m transaljam arabic-report --out results/tables/arabic_report.tsv --latex results/tables/arabic.tex
    python -m transaljam arabic-report --system byt5_augmented --system claude_opus_5_5
"""
import argparse
import sys
from pathlib import Path

from . import paths
from .data import read_tsv
from .metrics import align, arabic_flags, prepare, scored
from .score import GROUPS, read_systems, system_hypotheses

PAPER_SYSTEMS = ["rulebase", "byt5_original", "byt5_augmented", "byt5_dual_augmented", "rnn_dual_augmented", "claude_opus_5_5"]
HEADER = ["system", "no_arabic", "with_arabic", "arabic_only", "rest_of_arabic_lines",
          "dev_with_minus_no", "ratio_with_over_no", "arabic_minus_no", "rest_minus_no", "arabic_minus_rest"]


def edits(reference, hypothesis, part):
    """(edits, scored reference characters) of one line.  part: 'all' (everything scored), 'rest' (outside ``*...*``)
    or 'arabic' (inside ``*...*`` only)."""
    ref, inside = prepare(reference, arabic_flags(reference.lower()))
    hyp, _ = prepare(hypothesis)
    if part == "all":
        masked = [False] * len(ref)
    elif part == "rest":
        masked = inside
    else:
        masked = [not f for f in inside]
    n = 0
    for op in align(ref, hyp):
        if not scored(op, masked):
            continue
        i, j, _ = op
        a = ref[i] if i is not None else None
        b = hyp[j] if j is not None else None
        n += a != b
    return n, len(ref) - sum(masked)


def cer_of(lines, refs, hyps, part):
    e = t = 0
    for k in lines:
        a, b = edits(refs[k], hyps[k], part)
        e += a
        t += b
    return e / max(1, t), t


def report(hyps, refs):
    """Numbers (fractions) of one system: no_arabic, with_arabic, arabic_only, rest, then the deviations."""
    with_ar = [k for k in range(len(refs)) if "*" in refs[k]]
    without = [k for k in range(len(refs)) if "*" not in refs[k]]
    no, _ = cer_of(without, refs, hyps, "all")
    wa, _ = cer_of(with_ar, refs, hyps, "all")
    ar, scored_chars = cer_of(with_ar, refs, hyps, "arabic")
    rest, _ = cer_of(with_ar, refs, hyps, "rest")
    return [no, wa, ar, rest, wa - no, wa / no if no else float("nan"), ar - no, rest - no, ar - rest], scored_chars


def format_row(name, r):
    f = lambda x: f"{100 * x:.1f}"
    p = lambda x: f"{100 * x:+.1f}"
    return [name, f(r[0]), f(r[1]), f(r[2]), f(r[3]), p(r[4]), f"{r[5]:.2f}", p(r[6]), p(r[7]), p(r[8])]


def latex(entries):
    """The booktabs table of the paper. ``entries``: (system, numbers); bold = best of the column (lower is better)."""
    cols = [0, 3, 2, 8]                                   # no Arabic, aljamiado, Arabic, delta
    best = {c: min(round(100 * r[c], 1) for _, r in entries) for c in cols}
    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{1}{c}{No Arabic} & \multicolumn{3}{c}{Lines with Arabic} \\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}",
             r"Model & CER$\downarrow$ & Aljamiado$\downarrow$ & Arabic$\downarrow$ & $\Delta\downarrow$ \\"]
    for group, title in GROUPS:
        members = [(s, r) for s, r in entries if s["group"] == group]
        if not members:
            continue
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for s, r in members:
            cells = []
            for c in cols:
                v = round(100 * r[c], 1)
                text = f"{v:+.1f}" if c == 8 else f"{v:.1f}"
                cells.append(rf"\textbf{{{text}}}" if v == best[c] else text)
            lines.append(f"{s['label']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{CER (\%) on the out-of-domain test set. Lines without Arabic have no quoted passage; on the lines "
              r"with Arabic, ``Aljamiado'' scores the text outside the passages (between asterisks) and ``Arabic'' the "
              r"passages only; $\Delta$ is Arabic minus Aljamiado, in points, on the same lines. Bold: best of the column; "
              r"$\downarrow$: lower is better.}", r"\label{tab:arabic}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", help="id of a system of results/systems.tsv (repeatable; default: the paper table)")
    ap.add_argument("--out", help="write the table (TSV)")
    ap.add_argument("--latex", help="write the booktabs table of the paper")
    a = ap.parse_args(argv)
    pairs = read_tsv(paths.GROUND_TRUTH)
    refs = [t for _, t in pairs]
    by_id = {s["id"]: s for s in read_systems()}
    ids = a.system or PAPER_SYSTEMS
    entries = []
    for i in ids:
        hyps = system_hypotheses(by_id[i], False, pairs)
        numbers, chars = report(hyps, refs)
        entries.append((by_id[i], numbers))
    n_with = sum("*" in r for r in refs)
    print(f"{len(refs)} lines: {n_with} with Arabic, {len(refs) - n_with} without; {chars} scored characters in the Arabic passages", file=sys.stderr)
    table = [HEADER] + [format_row(s["label"], r) for s, r in entries]
    width = [max(len(x[c]) for x in table) for c in range(len(HEADER))]
    for row in table:
        print("  ".join(x.ljust(width[c]) if c == 0 else x.rjust(width[c]) for c, x in enumerate(row)))
    if a.out:
        Path(a.out).write_text("\n".join("\t".join(r) for r in table) + "\n", encoding="utf-8")
    if a.latex:
        Path(a.latex).write_text(latex(entries), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
