"""Build an augmented set from the Latin of a transaljam TSV (``abjad<TAB>latin``): the Latin is the source, the abjad is regenerated.

    python -m aljamiagen.augment.build data/dev.tsv out/dev_aug.tsv --seed 1 --enrich --arabic --arabize

Each line goes through ``make_pair`` (the options) and then ``noise.noisify`` (as ``generate.py``); lines that do not align or exceed
512 bytes are dropped.  Output: ``abjad<TAB>latin target`` without header, like train/dev/test.tsv of the transaljam data.
"""
import argparse
import csv
from pathlib import Path

from ..noise import make_rng, noisify
from . import make_pair
from .demo import counts


def read_latin(path) -> list:
    """The Latin column of ``abjad<TAB>latin``; a first line without Arabic letters is a header and is skipped."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 2 and r[1].strip()]
    if rows and not any("؀" <= c <= "ۿ" for c in rows[0][0]):
        rows = rows[1:]
    return [r[1].strip() for r in rows]


def build(source, target, seed: int, noise: bool = True, **options) -> dict:
    rng = make_rng(seed)
    kept, dropped = [], 0
    for latin in read_latin(source):
        latin_target, abjad = make_pair(latin, seed=rng, **options)
        if noise:
            noisy = noisify(latin_target, lambda _: abjad, seed=rng)
            latin_target, abjad = (noisy["osp"], noisy["abj"]) if noisy else ("", "")
        if not latin_target.strip() or not abjad.strip() or max(len(latin_target.encode()), len(abjad.encode())) > 512:
            dropped += 1
            continue
        kept.append((abjad, latin_target))
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        for abjad, latin_target in kept:
            handle.write(f"{abjad}\t{latin_target}\n")
    stats = counts([latin_target for _, latin_target in kept])
    return {"kept": len(kept), "dropped": dropped, "lines_with_arabic": sum("*" in t for _, t in kept), "counts": stats}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aljamiagen.augment.build")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--enrich", action="store_true")
    parser.add_argument("--arabic", action="store_true")
    parser.add_argument("--arabize", action="store_true")
    parser.add_argument("--bare-arabic", type=float, default=0.1)
    parser.add_argument("--no-noise", action="store_true", help="skip noise.noisify")
    a = parser.parse_args(argv)
    result = build(a.source, a.target, a.seed, noise=not a.no_noise, enrich=a.enrich, arabic=a.arabic,
                   arabize=a.arabize, bare_arabic=a.bare_arabic)
    print(f"{a.source} -> {a.target}: {result['kept']} lines kept, {result['dropped']} dropped, "
          f"{result['lines_with_arabic']} with Arabic")
    print("  " + "  ".join(f"{k} {v}" for k, v in sorted(result["counts"].items())))


if __name__ == "__main__":
    main()
