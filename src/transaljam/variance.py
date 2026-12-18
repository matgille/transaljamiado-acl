"""Mean and standard deviation of the error rates over the seeds of the same training.

    python -m transaljam variance --runs DIR [--out results/tables/variance.tsv]

``DIR`` holds the hypotheses of the extra runs, ``<system id>__seed<k>.tsv`` (written by ``variance_h100.sbatch``).  The paper's own run of the
same model (``results/hypotheses/``, seed 42 for ByT5 / mT5, seed 0 for the byte RNN) is the first seed.  The standard deviation is the
sample one (n - 1); with two or fewer runs it is not given.  CER, WER and SER are those of the results table (no diacritics); ``cer_diac`` is the
CER with the diacritics kept.
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

from . import paths
from .data import read_tsv
from .score import read_hypotheses, read_systems, score

COLUMNS = ["system", "label", "runs", "seeds", "cer_mean", "cer_std", "cer_min", "cer_max", "cer_diac_mean", "cer_diac_std",
           "wer_mean", "wer_std", "ser_mean", "ser_std"]


def paper_seed(system_id):
    return 0 if system_id.startswith("rnn") else 42


def collect(runs_dir, with_paper_run=True):
    """{system id: {seed: hypothesis file}} of the extra runs plus the paper's run (the shipped hypotheses of ``results/hypotheses``,
    unless the directory has the file of that seed: the models tested again, with ``with_paper_run=False`` only the directory)."""
    found = {}
    for path in sorted(Path(runs_dir).glob("*__seed*.tsv")):
        match = re.fullmatch(r"(.+)__seed(\d+)\.tsv", path.name)
        if match:
            found.setdefault(match.group(1), {})[int(match.group(2))] = path
    systems = {s["id"]: s for s in read_systems()}
    for system_id in found if with_paper_run else ():
        plain = systems[system_id]["plain"]
        found[system_id].setdefault(paper_seed(system_id), paths.HYPOTHESES / plain)
    return found, systems


def summarise(runs_dir, with_paper_run=True):
    pairs = read_tsv(paths.GROUND_TRUTH)
    refs = [t for _, t in pairs]
    found, systems = collect(runs_dir, with_paper_run)
    rows = []
    for system_id, seeds in found.items():
        cers, wers, sers, marked = [], [], [], []
        for seed in sorted(seeds):
            hypotheses = read_hypotheses(seeds[seed], len(refs))
            report = score(hypotheses, refs)
            cers.append(100 * report["cer"])
            wers.append(100 * report["wer"])
            sers.append(100 * report["ser"])
            marked.append(100 * score(hypotheses, refs, diacritics=True)["cer"])
        spread = (lambda x: f"{statistics.stdev(x):.2f}") if len(cers) > 2 else (lambda x: "")
        rows.append({"system": system_id, "label": systems[system_id]["label"], "runs": len(cers), "seeds": " ".join(map(str, sorted(seeds))),
                     "cer_mean": f"{statistics.mean(cers):.2f}", "cer_std": spread(cers), "cer_min": f"{min(cers):.2f}", "cer_max": f"{max(cers):.2f}",
                     "cer_diac_mean": f"{statistics.mean(marked):.2f}", "cer_diac_std": spread(marked),
                     "wer_mean": f"{statistics.mean(wers):.2f}", "wer_std": spread(wers),
                     "ser_mean": f"{statistics.mean(sers):.2f}", "ser_std": spread(sers)})
    order = [s["id"] for s in read_systems()]
    return sorted(rows, key=lambda r: order.index(r["system"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory of <system id>__seed<k>.tsv")
    ap.add_argument("--out", default=None, help="write the table (TSV)")
    ap.add_argument("--runs-only", action="store_true",
                    help="only the files of DIR: the paper's run is not taken from results/hypotheses (use it when DIR holds the models "
                         "tested again on another ground truth, the paper's run included)")
    a = ap.parse_args(argv)
    rows = summarise(a.runs, not a.runs_only)
    if not rows:
        print(f"no {a.runs}/<system id>__seed<k>.tsv yet")
        return
    cell = lambda r, k: f"{r[k + '_mean']:>7s} {r[k + '_std'] or '-':>5s}"
    print(f"{'system':32s}{'runs':>5s}{'CER mean':>10s}{'std':>6s}{'min':>7s}{'max':>7s}  {'CER+diac':>8s}{'std':>6s}  {'WER':>7s}{'std':>6s}  {'SER':>7s}{'std':>6s}")
    for r in rows:
        print(f"{r['label'][:31]:32s}{r['runs']:>5}{r['cer_mean']:>10s}{r['cer_std'] or '-':>6s}{r['cer_min']:>7s}{r['cer_max']:>7s}  "
              f"{cell(r, 'cer_diac')}  {cell(r, 'wer')}  {cell(r, 'ser')}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"written: {a.out}")


if __name__ == "__main__":
    main()
