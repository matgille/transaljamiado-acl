"""Development data (the CSIC manuscript lines) and the CER report."""
import csv
import statistics
import time
from pathlib import Path

from . import metrics, rules
from .baselines.rulebase import arabic_to_latin
from .normalize import clean_latin
from .transliterate import latin_to_abjad

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
DEV_FILE = DATA / "dev_csic_53_obf.tsv"
SPEED_FILE = DATA / "speed.txt"


def read_dev(path: str | Path = DEV_FILE) -> list:
    """List of ``(source, target)`` = (gold Arabic script, gold Latin) from the cleaned dev TSV."""
    with open(path, encoding="utf-8", newline="") as handle:
        return [(r["source"], r["target"]) for r in csv.DictReader(handle, delimiter="\t")]


def reference_latin(target: str) -> str:
    """The gold Latin as the reverse direction is scored against: lower-case, no editorial ``*``.

    Capitals and asterisks mark names and Arabic quotations in the edition; they are not in the script.
    """
    return target.lower().replace("*", "")


def report(pairs: list) -> dict:
    """CER of both directions, with and without diacritics."""
    forward = [(latin_to_abjad(t), s) for s, t in pairs]
    backward = [(arabic_to_latin(s), reference_latin(t)) for s, t in pairs]
    return {
        "latin_to_abjad": {"diacritics": metrics.corpus_cer(forward, True),
                           "plain": metrics.corpus_cer(forward, False)},
        "arabic_to_latin": {"diacritics": metrics.corpus_cer(backward, True),
                            "plain": metrics.corpus_cer(backward, False)},
    }


def _timed(function, items: list) -> tuple:
    """(outputs, seconds per item) of ``function`` over ``items``, one call each."""
    outputs, seconds = [], []
    for item in items:
        start = time.perf_counter()
        outputs.append(function(item))
        seconds.append(time.perf_counter() - start)
    return outputs, seconds


def _summary(seconds: list, characters: int) -> dict:
    ordered = sorted(seconds)
    return {
        "total_ms": 1000 * sum(seconds),
        "per_line_ms": [1000 * x for x in seconds],
        "mean_ms": 1000 * statistics.fmean(seconds),
        "median_ms": 1000 * statistics.median(seconds),
        "p95_ms": 1000 * ordered[int(0.95 * (len(ordered) - 1))],
        "max_ms": 1000 * ordered[-1],
        "chars_per_s": characters / sum(seconds),
    }


def speed(path: str | Path = SPEED_FILE) -> dict:
    """Time both directions line by line (one text = one line, one call each) and measure the round-trip loss.

    The round trip is Latin -> Arabic -> Latin; the loss is the CER between the line as the pipeline reads
    it (lower-cased, folded, NFKC: ``clean_latin``) and the result, with and without diacritics.
    """
    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle.read().split("\n") if line.strip()]
    start = time.perf_counter()
    rules.load_rules.cache_clear()
    known = rules.load_rules().known
    load_seconds = time.perf_counter() - start
    for line in lines:                                   # warm-up: regex caches, lazy imports
        arabic_to_latin(latin_to_abjad(line))
    arabic, forward = _timed(latin_to_abjad, lines)
    latin, backward = _timed(arabic_to_latin, arabic)
    reference = [clean_latin(line, known) for line in lines]
    pairs = list(zip(latin, reference))
    return {
        "texts": len(lines),
        "latin_chars": sum(map(len, lines)),
        "arabic_chars": sum(map(len, arabic)),
        "rule_load_ms": 1000 * load_seconds,
        "latin_to_abjad": _summary(forward, sum(map(len, lines))),
        "arabic_to_latin": _summary(backward, sum(map(len, arabic))),
        "round_trip_cer": {"diacritics": metrics.corpus_cer(pairs, True), "plain": metrics.corpus_cer(pairs, False)},
        "lines": lines,
        "worst_lines": sorted(((metrics.cer(h, r), r) for h, r in pairs), reverse=True)[:3],
    }
