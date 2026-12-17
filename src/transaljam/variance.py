"""Mean and standard deviation of the error rates over the seeds of the same training.

    python -m transaljam variance --runs DIR [--out results/tables/variance.tsv]

``DIR`` holds the hypotheses of the extra runs, ``<system id>__seed<k>.tsv`` (written by ``variance_h100.sbatch``).  The paper's own run of the
same model (``results/hypotheses/``, seed 42 for ByT5 / mT5, seed 0 for the byte RNN) is the first seed.  The standard deviation is the
sample one (n - 1); with two or fewer runs it is not given.  CER and WER are those of the results table (no diacritics).
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

from . import paths
from .data import read_tsv
from .score import read_hypotheses, read_systems, score

COLUMNS = ["system", "label", "runs", "seeds", "cer_mean", "cer_std", "cer_min", "cer_max", "wer_mean", "wer_std"]


def paper_seed(system_id):
    return 0 if system_id.startswith("rnn") else 42


def collect(runs_dir):
    """{system id: {seed: hypothesis file}} of the extra runs plus the paper's run."""
    found = {}
    for path in sorted(Path(runs_dir).glob("*__seed*.tsv")):
        match = re.fullmatch(r"(.+)__seed(\d+)\.tsv", path.name)
        if match:
            found.setdefault(match.group(1), {})[int(match.group(2))] = path
    systems = {s["id"]: s for s in read_systems()}
    for system_id in found:
        plain = systems[system_id]["plain"]
        found[system_id].setdefault(paper_seed(system_id), paths.HYPOTHESES / plain)
    return found, systems


def summarise(runs_dir):
    pairs = read_tsv(paths.GROUND_TRUTH)
    refs = [t for _, t in pairs]
    found, systems = collect(runs_dir)
    rows = []
    for system_id, seeds in found.items():
        cers, wers = [], []
        for seed in sorted(seeds):
            report = score(read_hypotheses(seeds[seed], len(refs)), refs)
            cers.append(100 * report["cer"])
            wers.append(100 * report["wer"])
        spread = (lambda x: f"{statistics.stdev(x):.2f}") if len(cers) > 2 else (lambda x: "")
        rows.append({"system": system_id, "label": systems[system_id]["label"], "runs": len(cers), "seeds": " ".join(map(str, sorted(seeds))),
                     "cer_mean": f"{statistics.mean(cers):.2f}", "cer_std": spread(cers), "cer_min": f"{min(cers):.2f}", "cer_max": f"{max(cers):.2f}",
                     "wer_mean": f"{statistics.mean(wers):.2f}", "wer_std": spread(wers)})
    order = [s["id"] for s in read_systems()]
    return sorted(rows, key=lambda r: order.index(r["system"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory of <system id>__seed<k>.tsv")
    ap.add_argument("--out", default=None, help="write the table (TSV)")
    a = ap.parse_args(argv)
    rows = summarise(a.runs)
    if not rows:
        print(f"no {a.runs}/<system id>__seed<k>.tsv yet")
        return
    print(f"{'system':32s}{'runs':>5s}{'CER mean':>10s}{'std':>7s}{'min':>7s}{'max':>7s}{'WER mean':>10s}{'std':>7s}")
    for r in rows:
        print(f"{r['label'][:31]:32s}{r['runs']:>5}{r['cer_mean']:>10s}{r['cer_std'] or '-':>7s}{r['cer_min']:>7s}{r['cer_max']:>7s}{r['wer_mean']:>10s}{r['wer_std'] or '-':>7s}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"written: {a.out}")


if __name__ == "__main__":
    main()
