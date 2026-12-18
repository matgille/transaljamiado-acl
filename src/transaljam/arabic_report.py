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

With ``--runs DIR`` (the directory of ``<system id>__seed<k>.tsv`` of ``transaljam variance``) the table is the mean and the standard
deviation over the seeds of every system of ``results/systems.tsv`` (the rule-based and prompted systems are single runs):

    python -m transaljam arabic-report --runs DIR [--runs-only] --out arabic_variance.tsv --latex arabic_variance.tex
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


NAMES = ["no_arabic", "with_arabic", "arabic_only", "rest_of_arabic_lines", "dev_with_minus_no", "ratio_with_over_no",
         "arabic_minus_no", "rest_minus_no", "arabic_minus_rest"]


def over_seeds(runs_dir, with_paper_run=True):
    """[(system, [numbers of each seed], seeds)] for every system of the paper: the seeds of ``runs_dir`` (plus the paper's run);
    a system without seeds (the rulebase, the prompted LLMs) is its one shipped run.  A trained system with no file is left out."""
    from .score import read_hypotheses
    from .variance import collect
    pairs = read_tsv(paths.GROUND_TRUTH)
    refs = [t for _, t in pairs]
    found, _ = collect(runs_dir, with_paper_run)
    out = []
    for s in read_systems():
        if s["paper"] != "yes":
            continue
        if s["id"] in found:
            seeds = sorted(found[s["id"]])
            runs = [report(read_hypotheses(found[s["id"]][k], len(refs)), refs)[0] for k in seeds]
        elif s["group"] in ("baseline", "zero-shot"):
            seeds, runs = [], [report(system_hypotheses(s, False, pairs), refs)[0]]
        else:
            continue
        out.append((s, runs, seeds))
    return out


def stats(runs):
    """(mean, std) of every number over the runs; the std (sample) is empty below 3 runs."""
    import statistics
    cols = list(zip(*runs))
    return [statistics.mean(c) for c in cols], [statistics.stdev(c) if len(c) > 2 else None for c in cols]


def variance_table(entries):
    header = ["system", "label", "runs", "seeds"] + [f"{n}_{k}" for n in NAMES for k in ("mean", "std")]
    rows = [header]
    for s, runs, seeds in entries:
        mean, std = stats(runs)
        cells = []
        for m, d, name in zip(mean, std, NAMES):
            fmt = (lambda x: f"{x:.2f}") if name == "ratio_with_over_no" else (lambda x: f"{100 * x:.2f}")
            cells += [fmt(m), "" if d is None else fmt(d)]
        rows.append([s["id"], s["label"], str(len(runs)), " ".join(map(str, seeds))] + cells)
    return rows


def variance_latex(entries):
    """The appendix table: every system of the paper, mean and standard deviation over the seeds (no deviation for a single run)."""
    cols = [0, 3, 2, 8]

    def cell(mean, std, c):
        text = f"{100 * mean[c]:+.1f}" if c == 8 else f"{100 * mean[c]:.1f}"
        return text if std[c] is None else rf"{text}\pmstd{{{100 * std[c]:.1f}}}"

    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{1}{c}{No Arabic} & \multicolumn{3}{c}{Lines with Arabic} \\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}",
             r"Model & CER$\downarrow$ & Aljamiado$\downarrow$ & Arabic$\downarrow$ & $\Delta\downarrow$ \\"]
    for group, title in GROUPS:
        members = [e for e in entries if e[0]["group"] == group]
        if not members:
            continue
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for s, runs, _ in members:
            mean, std = stats(runs)
            lines.append(f"{s['label']} & " + " & ".join(cell(mean, std, c) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{CER (\%) on the out-of-domain test set as in Table~\ref{tab:arabic}, mean $\pm$ standard deviation over the seeds "
              r"of each trained model (no deviation for the rule-based and prompted systems: a single run). $\downarrow$: lower is better.}",
              r"\label{tab:arabic-variance}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", help="id of a system of results/systems.tsv (repeatable; default: the paper table)")
    ap.add_argument("--out", help="write the table (TSV)")
    ap.add_argument("--latex", help="write the booktabs table of the paper")
    ap.add_argument("--runs", help="directory of <system id>__seed<k>.tsv: mean and std over the seeds, every system of the paper")
    ap.add_argument("--runs-only", action="store_true", help="with --runs: the paper's run is the file of the directory too, not results/hypotheses")
    a = ap.parse_args(argv)
    if a.runs:
        entries = over_seeds(a.runs, not a.runs_only)
        table = variance_table(entries)
        show = ["label", "runs", "no_arabic_mean", "no_arabic_std", "rest_of_arabic_lines_mean", "rest_of_arabic_lines_std",
                "arabic_only_mean", "arabic_only_std", "arabic_minus_rest_mean", "arabic_minus_rest_std"]
        idx = [table[0].index(c) for c in show]
        view = [[r[i] for i in idx] for r in table]
        view[0] = ["system", "runs", "no Arabic", "std", "aljamiado", "std", "Arabic", "std", "A-aljam.", "std"]
        width = [max(len(x[c]) for x in view) for c in range(len(show))]
        for row in view:
            print("  ".join(x.ljust(width[c]) if c == 0 else x.rjust(width[c]) for c, x in enumerate(row)))
        if a.out:
            Path(a.out).write_text("\n".join("\t".join(r) for r in table) + "\n", encoding="utf-8")
        if a.latex:
            Path(a.latex).write_text(variance_latex(entries), encoding="utf-8")
        return 0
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
