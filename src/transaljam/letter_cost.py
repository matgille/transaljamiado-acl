"""What a wrong letter costs in CER: the share of every reference letter in the character error rate.

    python -m transaljam letter-cost [--system byt5_dual_augmented ...] [--diacritics] [--top 15]

One wrong character costs ``100 / N`` CER points, N being the number of scored reference characters (4,222 of them inside the Arabic
passages included).  The CER is the sum, over the reference letters, of the errors made on that letter (substituted or deleted: the
reference letter is the one that is wrong) plus the insertions (a letter that the reference does not have).  So for a letter c::

    errors(c)   substitutions and deletions of c           error rate = errors(c) / count(c)
    cost(c)     100 * errors(c) / N                        CER points, the sum over all letters + the insertions = the CER
    share(c)    errors(c) / all the edits                  how much of the CER this letter explains

Without ``--diacritics`` the marks are not characters (the CER of the table: ḏ and d are the same letter); with it they are, and a
wrong mark is one edit like a wrong letter, so the cost of the scribal marks shows.  Output: ``results/tables/letter_cost.tsv``
(every letter of every system, both settings) and a summary on the screen.
"""
import argparse
import csv
import unicodedata as ud
from collections import Counter

from . import paths
from .arabic_report import PAPER_SYSTEMS
from .data import read_tsv
from .metrics import EPS
from .score import read_systems, score, system_hypotheses

COLUMNS = ["system", "diacritics", "letter", "kind", "count", "errors", "error_rate", "cost_cer_points", "share_of_edits",
           "most_common_error"]
TABLE = paths.RESULTS / "tables" / "letter_cost.tsv"
VOWELS = set("aeiou")


def kind(char):
    if char == EPS:
        return "none"
    if ud.combining(char):
        return "mark"
    if char in VOWELS:
        return "vowel"
    return "consonant" if char.isalpha() else "other"


def costs(report):
    """Rows of the cost of every letter and of the insertions, from a ``detailed_report`` (its confusion Counter)."""
    confusion, total = report["confusion"], report["chars"]
    edits = sum(n for (a, b), n in confusion.items() if a != b)
    count, errors, wrong = Counter(), Counter(), {}
    inserted = Counter()
    for (a, b), n in confusion.items():
        if a == EPS:
            inserted[b] += n
            continue
        count[a] += n
        if a != b:
            errors[a] += n
            wrong.setdefault(a, Counter())[b] += n
    rows = []
    for letter in count:
        top = wrong.get(letter, Counter()).most_common(1)
        rows.append({"letter": letter, "kind": kind(letter), "count": count[letter], "errors": errors[letter],
                     "error_rate": errors[letter] / count[letter], "cost_cer_points": 100 * errors[letter] / total,
                     "share_of_edits": errors[letter] / max(1, edits),
                     "most_common_error": f"{top[0][0] if top[0][0] != EPS else '(deleted)'} x{top[0][1]}" if top else ""})
    n_inserted = sum(inserted.values())
    rows.append({"letter": "(inserted)", "kind": "insertion", "count": 0, "errors": n_inserted, "error_rate": 0.0,
                 "cost_cer_points": 100 * n_inserted / total, "share_of_edits": n_inserted / max(1, edits),
                 "most_common_error": ", ".join(f"{c} x{n}" for c, n in inserted.most_common(3))})
    return sorted(rows, key=lambda r: -r["cost_cer_points"]), total, edits


def by_kind(rows):
    out = Counter()
    for r in rows:
        out[r["kind"]] += r["cost_cer_points"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", nargs="*", default=None, help="system ids of results/systems.tsv (default: the systems of the paper's Arabic report)")
    ap.add_argument("--top", type=int, default=12, help="letters shown on the screen per system")
    ap.add_argument("--out", default=str(TABLE))
    a = ap.parse_args(argv)
    pairs = read_tsv(paths.GROUND_TRUTH)
    references = [t for _, t in pairs]
    systems = {s["id"]: s for s in read_systems()}
    table = []
    for system_id in a.system or PAPER_SYSTEMS:
        hyps = system_hypotheses(systems[system_id], False, pairs)
        for diacritics in (False, True):
            rows, total, edits = costs(score(hyps, references, diacritics))
            for r in rows:
                table.append({"system": system_id, "diacritics": diacritics, **r})
            groups = by_kind(rows)
            print(f"\n== {systems[system_id]['label']}, {'with' if diacritics else 'without'} diacritics: {total} characters, "
                  f"{edits} edits, CER {100 * edits / total:.2f} (one wrong character = {100 / total:.4f} points)")
            print("   by kind: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(groups.items(), key=lambda kv: -kv[1])))
            print(f"   {'letter':10s}{'count':>7s}{'errors':>8s}{'err %':>8s}{'cost':>8s}{'share %':>9s}  most common error")
            for r in rows[:a.top]:
                print(f"   {r['letter']:10s}{r['count']:>7d}{r['errors']:>8d}{100 * r['error_rate']:>8.1f}{r['cost_cer_points']:>8.2f}"
                      f"{100 * r['share_of_edits']:>9.1f}  {r['most_common_error']}")
    with open(a.out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in table:
            writer.writerow({**r, "error_rate": f"{r['error_rate']:.4f}", "cost_cer_points": f"{r['cost_cer_points']:.4f}",
                             "share_of_edits": f"{r['share_of_edits']:.4f}"})
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
