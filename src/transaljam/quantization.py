"""CER of the models after quantisation: the same 823 test lines, the same beam, a lower numerical precision.

    python -m transaljam quantization        # the two dual-input models (ByT5, byte RNN) at fp32, int8 and nf4

Precisions: fp32 (reference), bf16 / fp16 (weights cast), int8 (dynamic quantisation of the linear layers, adapter merged, runs on the
CPU), bnb-int8 / nf4 (bitsandbytes, ByT5/mT5 on a CUDA GPU, the LoRA stays in 16 bits).  A combination that does not apply is skipped.
Writes the hypotheses of each run to ``results/quantization/<model>__<precision>.tsv`` and one row per run to
``results/tables/quantization.tsv`` (CER, WER, space error rate with and without diacritics, size of the weights, seconds for the 823 lines;
a row is replaced when the same combination is run again).  ``--rescore`` recomputes the error rates of the table from the stored hypotheses.
Seconds are wall-clock on the machine of the run (see ``device``) and only compare rows of the same device.
"""
import argparse
import csv
import time

from . import paths
from .data import one_line, read_tsv
from .score import read_hypotheses, score

COLUMNS = ["model", "precision", "device", "cer", "cer_diacritics", "wer", "ser", "size_mb", "seconds"]
TABLE = paths.RESULTS / "tables" / "quantization.tsv"
HYPOTHESES = paths.RESULTS / "quantization"


def read_table(path=TABLE):
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(rows, path=TABLE):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["model"], ["fp32", "bf16", "fp16", "int8", "bnb-int8", "nf4"].index(r["precision"])))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rates(hypotheses, references):
    plain, marks = score(hypotheses, references), score(hypotheses, references, diacritics=True)
    return {"cer": f"{plain['cer']:.4f}", "cer_diacritics": f"{marks['cer']:.4f}", "wer": f"{plain['wer']:.4f}", "ser": f"{plain['ser']:.4f}"}


def applicable(model_name, precision, device):
    if precision in ("bnb-int8", "nf4"):
        return model_name.split("-")[0] != "rnn" and device.startswith("cuda")
    return True


def run(a):
    import torch
    from .annotate import Transliterator
    pairs = read_tsv(a.tsv)[: a.n]
    sources, references = [s for s, _ in pairs], [t for _, t in pairs]
    rows = {(r["model"], r["precision"]): r for r in read_table()}
    HYPOTHESES.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        for precision in a.precisions:
            device = "cpu" if precision == "int8" else ("cuda" if torch.cuda.is_available() else "cpu")
            if not applicable(name, precision, device):
                print(f"skip {name} {precision}")
                continue
            model = Transliterator.from_pretrained(f"{a.models_dir}/{name}", precision=precision, device=device)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            hyps = model.transliterate(sources, a.beams, a.batch)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            with open(HYPOTHESES / f"{name}__{precision}.tsv", "w", encoding="utf-8") as handle:
                handle.write("line\tlatin\n")
                handle.writelines(f"{k}\t{one_line(h)}\n" for k, h in enumerate(hyps, 1))
            row = {"model": name, "precision": precision, "device": device, **rates(hyps, references),
                   "size_mb": f"{model.size_bytes() / 1e6:.0f}", "seconds": f"{seconds:.0f}"}
            rows[(name, precision)] = row
            write_table(list(rows.values()))                                  # after every run: an interrupted study keeps its rows
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()


def rescore(a):
    references = [t for _, t in read_tsv(a.tsv)]
    rows = read_table()
    for row in rows:
        row.update(rates(read_hypotheses(HYPOTHESES / f"{row['model']}__{row['precision']}.tsv", len(references)), references))
    write_table(rows)
    print(f"rescored {len(rows)} rows of {TABLE}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["byt5-augmented-dual", "rnn-augmented-dual"],
                    help="directories of --models-dir (the names of src/transaljam/models.tsv)")
    ap.add_argument("--precisions", nargs="+", default=["fp32", "int8", "bnb-int8", "nf4"])
    ap.add_argument("--models-dir", default=str(paths.ROOT / "models"))
    ap.add_argument("--tsv", default=str(paths.GROUND_TRUTH))
    ap.add_argument("--n", type=int, default=823)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rescore", action="store_true", help="recompute the error rates from the stored hypotheses (no model)")
    a = ap.parse_args(argv)
    (rescore if a.rescore else run)(a)


if __name__ == "__main__":
    main()
