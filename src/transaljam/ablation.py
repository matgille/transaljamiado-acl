"""The ablation table: the error rate of a model trained on each set of ``aljamiagen.augment.ablation``.

    python -m transaljam ablation --runs DIR [--out results/tables/ablation.tsv] [--latex results/tables/ablation.tex]

``DIR`` holds the hypotheses on the 823 manuscript lines, ``<set>__seed<k>.tsv`` (written by ``ablation_rnn_h100.sbatch``).  Scoring is that of the
results table (``transaljam score``): CER and WER without diacritics, and the CER with them.  With several seeds the CER is the mean and ``cer_std``
the sample standard deviation (two or more seeds).  ``delta`` is the change of CER: for ``add-*`` against the previous step, for ``drop-*``
against the whole augmentation (``add-09-bare``); a sets that is not finished yet is left out and its deltas stay empty.
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

from aljamiagen.augment import ablation as sets

from . import paths
from .data import read_tsv
from .score import read_hypotheses, score

COLUMNS = ["set", "series", "change", "seeds", "cer", "cer_std", "wer", "ser", "cer_diacritics", "cer_diacritics_std", "delta"]
FULL = "add-09-bare"


def change_of(name: str) -> str:
    kind, _, group = name.partition("-")
    if name == "add-00-baseline":
        return "baseline (noise only)"
    group = group.split("-", 1)[-1] if kind == "add" else group
    return {"add": "+ ", "drop": "- "}[kind] + group


def collect(runs_dir) -> dict:
    """{set: {seed: file}}"""
    found = {}
    for path in sorted(Path(runs_dir).glob("*__seed*.tsv")):
        match = re.fullmatch(r"(.+)__seed(\d+)\.tsv", path.name)
        if match:
            found.setdefault(match.group(1), {})[int(match.group(2))] = path
    return found


def summarise(runs_dir) -> list:
    refs = [t for _, t in read_tsv(paths.GROUND_TRUTH)]
    found = collect(runs_dir)
    rows, cer_of = [], {}
    for name in sets.series("all"):
        if name not in found:
            continue
        cers, wers, sers, marked = [], [], [], []
        for seed in sorted(found[name]):
            hyps = read_hypotheses(found[name][seed], len(refs))
            report, with_marks = score(hyps, refs), score(hyps, refs, diacritics=True)
            cers.append(100 * report["cer"])
            wers.append(100 * report["wer"])
            sers.append(100 * report["ser"])
            marked.append(100 * with_marks["cer"])
        cer_of[name] = statistics.mean(cers)
        rows.append({"set": name, "series": name.split("-")[0], "change": change_of(name), "seeds": " ".join(map(str, sorted(found[name]))),
                     "cer": f"{cer_of[name]:.2f}", "cer_std": f"{statistics.stdev(cers):.2f}" if len(cers) > 1 else "",
                     "wer": f"{statistics.mean(wers):.2f}", "ser": f"{statistics.mean(sers):.2f}",
                     "cer_diacritics": f"{statistics.mean(marked):.2f}",
                     "cer_diacritics_std": f"{statistics.stdev(marked):.2f}" if len(marked) > 1 else "", "delta": ""})
    order = list(sets.series("all"))
    for row in rows:
        name = row["set"]
        if name.startswith("drop-"):
            reference = FULL
        else:
            index = order.index(name)
            reference = order[index - 1] if name != "add-00-baseline" else None
        if reference in cer_of:
            row["delta"] = f"{cer_of[name] - cer_of[reference]:+.2f}"
    return rows


def write_latex(rows, path) -> None:
    lines = []
    for series, caption in (("add", "cumulative"), ("drop", "leave one out")):
        lines += ["\\begin{tabular}{llrrrrr}", "\\toprule", f"Set ({caption}) & Change & CER & $\\Delta$ & WER & SER & CER (diacr.) \\\\", "\\midrule"]
        for row in rows:
            if row["series"] == series:
                cer = row["cer"] + (f" $\\pm$ {row['cer_std']}" if row["cer_std"] else "")
                lines.append(f"{row['set'].replace('_', '-')} & {row['change']} & {cer} & {row['delta'] or '--'} & {row['wer']} & {row['ser']} & {row['cer_diacritics']} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory of <set>__seed<k>.tsv")
    ap.add_argument("--out", default=None, help="write the table (TSV)")
    ap.add_argument("--latex", default=None, help="write the table as LaTeX (booktabs)")
    a = ap.parse_args(argv)
    rows = summarise(a.runs)
    total = len(sets.series("all"))
    if not rows:
        print(f"no {a.runs}/<set>__seed<k>.tsv yet")
        return
    print(f"ablation of the augmentation: {len(rows)} of {total} sets finished (error rates %, {len(read_tsv(paths.GROUND_TRUTH))} manuscript lines)")
    print(f"{'set':22s}{'change':24s}{'seeds':>7s}{'CER':>7s}{'std':>6s}{'delta':>7s}{'WER':>7s}{'SER':>7s}{'CER+diacr.':>11s}")
    for r in rows:
        print(f"{r['set']:22s}{r['change']:24s}{r['seeds']:>7s}{r['cer']:>7s}{r['cer_std'] or '-':>6s}{r['delta'] or '-':>7s}{r['wer']:>7s}{r['ser']:>7s}{r['cer_diacritics']:>11s}")
    missing = [n for n in sets.series("all") if n not in {r['set'] for r in rows}]
    if missing:
        print(f"not finished: {', '.join(missing)}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"written: {a.out}")
    if a.latex:
        write_latex(rows, a.latex)
        print(f"written: {a.latex}")


if __name__ == "__main__":
    main()
