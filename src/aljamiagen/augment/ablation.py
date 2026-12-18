"""Ablation sets: the augmented data with knobs switched on or off, one set per setting, for the appendix.

Every feature of the augmentation and of the noise is a *knob*.  A set is the Latin of a source TSV (``abjad<TAB>latin``, default the
synthetic data) run through ``make_pair`` and ``noisify`` with some knobs on and the others off.  Two series:

    add     cumulative: the baseline, then one knob more at a time, up to the full augmentation   (add-00-baseline ... add-09-bare)
    drop    leave one out: the full augmentation with a single knob (a group of knobs) switched off   (drop-dental ... drop-spacing)

    python -m aljamiagen.augment.ablation list
    python -m aljamiagen.augment.ablation build --source data/synthetic --out data/ablation --series all --jobs 8
    python -m aljamiagen.augment.ablation build --source data/synthetic --out data/ablation --name mine --on dental,length,allah
    python -m aljamiagen.augment.ablation stats data/ablation --out results/tables/ablation_sets.tsv

Each set is a folder ``<out>/<name>/{train,dev,test}.tsv`` (the format of ``data/augmented``) and a ``manifest.json``.

Switching a knob off sets its rates to 0; the draws are still made.  And every line has its **own random streams** (one per component:
passages, enrich, arabize, noise, all derived from ``seed``, the split and the line number), so two sets that differ by one knob of the
letters, of the arabisation or of the noise differ *only* by that knob, line by line: the same scribe, the same letters drawn.  (The passages
change the text before the letters are drawn: a set with and one without them are comparable in distribution, not line by line.)
Standard library only.
"""
import argparse
import json
import random
import sys
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path

from ..noise import noisify
from . import enrich as _enrich, make_pair, passages as _passages
from .build import read_latin
from .demo import counts

SPLITS = ("train", "dev", "test")
SEED_OFFSET = {"train": 0, "dev": 1, "test": 2}

# --- the knobs ---------------------------------------------------------------------------------------------------------
# name -> (module of the rates, overrides that switch it off, what it is).  ``flag`` knobs are not rates (see ``settings``).
KNOBS = {
    # scribal letters written into the Latin (``enrich``)
    "dental":    ("enrich", {"ḏ_dhal": 0.0, "ḏ": 0.0, "ḍ": 0.0, "ṭ": 0.0}, "ḏ ḍ ṭ: d, t written with the dental letters (a scribe writes ذ)"),
    "length":    ("enrich", {"ī_stressed": 0.0, "ī": 0.0, "ūō_stressed": 0.0, "ūō_stressed_other": 0.0, "ūō": 0.0},
                  "ī ō ū: vowel length (ي و of prolongation)"),
    "ayn":       ("enrich", {"ʿa_initial": (0.0, 0.0), "ʿa_hiatus": 0.0}, "ʿa: initial a and hiatus a written with ع"),
    "ha":        ("enrich", {"ḥ": 0.0, "ḫ": 0.0}, "ḥ ḫ: h written with ح خ"),
    "qaf":       ("enrich", {"q": (0.0, 0.0)}, "q qü: c written with ق (casa -> qasa, cuerpo -> qüerpo)"),
    "copula":    ("enrich", {"e_to_y": 0.0}, "the copula e written y"),
    # letters that exist only in Arabic (``arabize``)
    "arabize":   ("arabize", {"s": 0.0, "t": 0.0, "z": 0.0}, "ṣ ṯ ẓ: s, t, z written with the emphatic or interdental letters"),
    # Arabic passages (``arabic``)
    "allah":     ("passages", {"dios_to_allah": 0.0}, "dios -> Allah (and the eulogy after it)"),
    "muhammad":  ("passages", {"muhammad": 0.0}, "Mahoma -> Muḥammad (and the eulogy after it)"),
    "prophets":  ("passages", {"eulogy_after_prophet": 0.0}, "the eulogy after a prophet's name"),
    "terms":     ("passages", {"isolated_term": 0.0}, "an isolated term of the Arabic lexicon inserted anywhere"),
    "formulas":  ("passages", {"opening_formula": 0.0}, "an opening formula (basmala, taṣliya) at the start of the excerpt"),
    "bare":      ("flag", {"bare_arabic": 0.0}, "10 % of the excerpts write their Arabic passages without vowels (as the ground truth does)"),
    # noise (``noisify``)
    "glue":      ("flag", {"glue": 0.0}, "function words glued to the next word in the abjad (90 %)"),
    "harakat":   ("flag", {"harakat": 0.0}, "6 % of the short vowels dropped from the abjad (HTR noise)"),
    "spacing":   ("flag", {"spacing": False}, "random spaces inserted (4 %) and removed (7 %) (HTR noise)"),
}
PASSAGE_KNOBS = [k for k, v in KNOBS.items() if v[0] == "passages"]
NOISE_KNOBS = ["glue", "harakat", "spacing"]

# The groups of the two series: a group is switched as a whole.  The order of the letters is their frequency in the ground truth
# (ḏ ḍ ṭ 591, ī ō ū 184, ʿ 158, ḥ ḫ 110, ṣ ṯ ẓ 84), then the others, then the Arabic passages (38 % of the characters of the ground truth).
GROUPS = {"dental": ["dental"], "length": ["length"], "ayn": ["ayn"], "ha": ["ha"], "arabize": ["arabize"], "qaf": ["qaf"],
          "copula": ["copula"], "passages": PASSAGE_KNOBS, "bare": ["bare"],
          "glue": ["glue"], "harakat": ["harakat"], "spacing": ["spacing"]}
ADD_ORDER = ["dental", "length", "ayn", "ha", "arabize", "qaf", "copula", "passages", "bare"]
LETTERS = ("dental", "length", "ayn", "ha", "qaf", "copula")
FULL = [k for k in KNOBS]


def series(name: str) -> dict:
    """``{set name: knobs on}`` of a series (``add``, ``drop`` or ``all``)."""
    sets = {}
    if name in ("add", "all"):
        on = []
        sets["add-00-baseline"] = [k for k in NOISE_KNOBS]
        for i, group in enumerate(ADD_ORDER, 1):
            on = on + GROUPS[group]
            sets[f"add-{i:02d}-{group}"] = on + NOISE_KNOBS
    if name in ("drop", "all"):
        for group, knobs in GROUPS.items():
            sets[f"drop-{group}"] = [k for k in FULL if k not in knobs]
    if not sets:
        raise ValueError(f"unknown series {name!r} (add, drop, all)")
    return sets


@contextmanager
def rates(on):
    """Patch the rates of the knobs that are off for the duration of the block; restored afterwards (one process at a time)."""
    off = [k for k in KNOBS if k not in on]
    saved = {"enrich": dict(_enrich.RATES), "passages": dict(_passages.RATES)}
    saved_arabize = dict(_enrich.RATES["arabize"])
    try:
        for knob in off:
            where, overrides, _ = KNOBS[knob]
            if where == "enrich":
                _enrich.RATES.update(overrides)
            elif where == "passages":
                _passages.RATES.update(overrides)
            elif where == "arabize":
                _enrich.RATES["arabize"] = {**_enrich.RATES["arabize"], **overrides}
        yield
    finally:
        _enrich.RATES.clear(); _enrich.RATES.update(saved["enrich"]); _enrich.RATES["arabize"] = saved_arabize
        _passages.RATES.clear(); _passages.RATES.update(saved["passages"])


def settings(on) -> dict:
    """The arguments of ``make_pair`` and ``noisify`` for the knobs that are on."""
    on = set(on)
    unknown = on - set(KNOBS)
    if unknown:
        raise ValueError(f"unknown knobs {sorted(unknown)}; known: {', '.join(KNOBS)}")
    return {
        "pair": {"enrich": bool(on & set(LETTERS)), "arabize": "arabize" in on, "arabic": bool(on & set(PASSAGE_KNOBS)),
                 "bare_arabic": 0.1 if "bare" in on else 0.0},
        "noise": {"glue": 0.9 if "glue" in on else 0.0, "harakat": 0.06 if "harakat" in on else 0.0, "spacing": "spacing" in on},
    }


def streams_of(seed: int, split: str, index: int):
    """``name -> random.Random``: always the same object for a name, the same draws for the same line whatever the knobs."""
    made = {}
    return lambda name: made.setdefault(name, random.Random(f"{seed}:{split}:{index}:{name}"))


def make_line(latin: str, on, seed: int, split: str, index: int):
    """``(abjad, latin target)`` of one line for the knobs ``on``, or None (the Latin and the abjad do not align, or over 512 bytes).
    Call inside ``rates(on)``."""
    config = settings(on)
    streams = streams_of(seed, split, index)
    latin_target, abjad = make_pair(latin, streams=streams, **config["pair"])
    noisy = noisify(latin_target, lambda _: abjad, seed=streams("noise"), **config["noise"])
    if not noisy:
        return None
    latin_target, abjad = noisy["osp"], noisy["abj"]
    if not latin_target.strip() or not abjad.strip() or max(len(latin_target.encode()), len(abjad.encode())) > 512:
        return None
    return abjad, latin_target


def build_split(source, target, on, seed: int, split: str) -> dict:
    """One split of one set; the seed of the line is derived from ``seed``, the split and the line number."""
    kept, dropped = [], 0
    with rates(on):
        for i, latin in enumerate(read_latin(source)):
            line = make_line(latin, on, seed, split, i)
            if line is None:
                dropped += 1
            else:
                kept.append(line)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        for abjad, latin_target in kept:
            handle.write(f"{abjad}\t{latin_target}\n")
    return {"kept": len(kept), "dropped": dropped, "counts": dict(counts([t for _, t in kept]))}


def _job(job):
    name, on, source, out, seed, split = job
    return name, split, build_split(Path(source) / f"{split}.tsv", Path(out) / name / f"{split}.tsv", on, seed + SEED_OFFSET[split], split)


def build(sets: dict, source, out, seed: int = 1, jobs: int = 1, splits=SPLITS, log=print) -> dict:
    """Write every set of ``sets`` (``{name: knobs on}``); returns the per-set manifests."""
    work = [(name, on, str(source), str(out), seed, split) for name, on in sets.items() for split in splits]
    manifests = {name: {"set": name, "knobs_on": sorted(on, key=list(KNOBS).index), "seed": seed, "source": str(source), "splits": {}}
                 for name, on in sets.items()}
    pool = Pool(jobs) if jobs > 1 else None
    try:
        for name, split, result in (pool.imap_unordered(_job, work) if pool else map(_job, work)):
            manifests[name]["splits"][split] = result
            log(f"{name:24s} {split:5s} {result['kept']:6d} lines, {result['dropped']} dropped")
    finally:
        if pool:
            pool.close()
            pool.join()
    for name, manifest in manifests.items():
        Path(out, name).mkdir(parents=True, exist_ok=True)
        (Path(out) / name / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifests


COLUMNS = ["set", *KNOBS, "train_lines", "dropped"]
LETTER_COLUMNS = ["ḏ", "ḍ", "ṭ", "ṣ", "ṯ", "ẓ", "ḥ", "ḫ", "ʿ", "ī", "ō", "ū", "q", "ü (qü)", "*passages*"]


def stats(directory, out=None) -> list:
    """One row per set of ``directory`` (read from the manifests): the knobs on and the counts of the special letters in the train split."""
    rows = []
    for path in sorted(Path(directory).glob("*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        train = manifest["splits"].get("train", {})
        row = {"set": manifest["set"], "train_lines": train.get("kept", 0), "dropped": train.get("dropped", 0)}
        row.update({k: "1" if k in manifest["knobs_on"] else "0" for k in KNOBS})
        row.update({k: train.get("counts", {}).get(k, 0) for k in LETTER_COLUMNS})
        rows.append(row)
    if out:
        with open(out, "w", encoding="utf-8", newline="") as handle:
            handle.write("\t".join(COLUMNS + LETTER_COLUMNS) + "\n")
            for row in rows:
                handle.write("\t".join(str(row[c]) for c in COLUMNS + LETTER_COLUMNS) + "\n")
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aljamiagen.augment.ablation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the knobs and the sets of the series")
    b = sub.add_parser("build", help="write the sets")
    b.add_argument("--source", default="data/synthetic", help="folder with train.tsv, dev.tsv, test.tsv (abjad<TAB>latin): the Latin is the source")
    b.add_argument("--out", default="data/ablation")
    b.add_argument("--series", choices=["add", "drop", "all"], help="a whole series")
    b.add_argument("--only", help="with --series: build only this set of the series (e.g. add-03-ayn); one Slurm task = one set")
    b.add_argument("--name", help="a single custom set (with --on)")
    b.add_argument("--on", default="", help="knobs of the custom set, comma separated (see `list`); the others are off")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--jobs", type=int, default=1, help="processes (one per set and split)")
    b.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    s = sub.add_parser("stats", help="table of the special letters per set")
    s.add_argument("directory")
    s.add_argument("--out")
    a = parser.parse_args(argv)
    if a.command == "list":
        print("knobs (the groups of the two series are marked):")
        for name, (_, _, doc) in KNOBS.items():
            print(f"  {name:10s} {doc}")
        for kind in ("add", "drop"):
            print(f"\nseries {kind}:")
            for name, on in series(kind).items():
                print(f"  {name:24s} on: {', '.join(on)}")
        return
    if a.command == "stats":
        rows = stats(a.directory, a.out)
        cols = ["set", "train_lines", *LETTER_COLUMNS]
        print("  ".join(f"{c[:9]:>9s}" if i else f"{c:24s}" for i, c in enumerate(cols)))
        for row in rows:
            print("  ".join(f"{row[c]!s:>9}" if i else f"{row[c]:24s}" for i, c in enumerate(cols)))
        return
    if bool(a.series) == bool(a.name):
        parser.error("give --series, or --name with --on")
    sets = series(a.series) if a.series else {a.name: [k for k in a.on.split(",") if k]}
    if a.only:
        if a.only not in sets:
            parser.error(f"--only {a.only!r} is not in the series: {', '.join(sets)}")
        sets = {a.only: sets[a.only]}
    build(sets, a.source, a.out, a.seed, a.jobs, a.splits, log=lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    main()
