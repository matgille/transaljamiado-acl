"""Loading and validating the human-written rule table (``latin_to_aljamia_v2.tsv``).

One TSV row = one rewrite option.  Columns used:

    Abjad    Arabic output (verbatim; a trailing space is meaningful)
    Probs    probability of this option among the rows that share the same regexp
    Regexp   Python regular expression applied to the evolving text
    ordre    position in the pipeline (rows are applied in this order)

``Latin``, ``Unicode`` and ``Position`` are documentation.  Rows that share one regexp are the
alternatives of a single :class:`Group`, placed at the first of their rows.  This module only reads
and checks the table; applying it is the job of :mod:`aljamiagen.transliterate`.
"""
import csv
import re
import unicodedata as ud
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

from .normalize import mixed_form

DEFAULT_TABLE = "latin_to_aljamia_v2.tsv"
PROB_TOLERANCE = 1e-6


class RuleError(ValueError):
    """The rule table is malformed."""


@dataclass(frozen=True)
class Option:
    """One possible output of a rule."""
    abjad: str
    prob: float


@dataclass(frozen=True)
class Group:
    """All options sharing one regexp, applied as a single ``re.sub``."""
    regexp: str
    pattern: "re.Pattern"
    options: tuple
    ordre: int

    @property
    def default(self) -> Option:
        """The most probable option (first one wins a tie)."""
        return max(self.options, key=lambda o: o.prob)


@dataclass(frozen=True)
class RuleSet:
    groups: tuple               # pipeline order
    rows: tuple                 # raw rows, for the reverse direction and documentation
    known: frozenset            # non-ASCII characters mentioned by the table (kept by the normaliser)


def _read_rows(handle) -> list:
    rows = []
    for number, row in enumerate(csv.DictReader(handle, delimiter="\t"), 2):
        row = {(k or "").strip(): (v or "").rstrip("\r") for k, v in row.items()}
        if not row.get("Regexp"):
            continue
        try:
            row["ordre"] = int(row["ordre"])
            row["Probs"] = float(row["Probs"]) if row.get("Probs", "").strip() else None
        except ValueError as exc:
            raise RuleError(f"line {number}: bad ordre/Probs ({exc})") from exc
        for column in ("Latin", "Abjad", "Regexp"):
            row[column] = mixed_form(row[column])
        row["line"] = number
        rows.append(row)
    return rows


def _build_groups(rows: list) -> tuple:
    ordres = [r["ordre"] for r in rows]
    if len(set(ordres)) != len(ordres):
        raise RuleError("`ordre` must be unique per row")
    by_regexp: dict = {}
    for row in sorted(rows, key=lambda r: r["ordre"]):
        by_regexp.setdefault(row["Regexp"], []).append(row)
    groups = []
    for regexp, items in by_regexp.items():
        try:
            pattern = re.compile(regexp)
        except re.error as exc:
            raise RuleError(f"line {items[0]['line']}: bad regexp {regexp!r} ({exc})") from exc
        probs = [i["Probs"] if i["Probs"] is not None else 1.0 for i in items]
        total = sum(probs)
        if len(items) > 1 and abs(total - 1.0) > 1e-3:
            raise RuleError(f"line {items[0]['line']}: probabilities of {regexp!r} sum to {total:.3f}")
        options = tuple(Option(mixed_form(i["Abjad"]), p / total) for i, p in zip(items, probs))
        groups.append(Group(regexp, pattern, options, items[0]["ordre"]))
    return tuple(groups)


def parse_rules(handle) -> RuleSet:
    """Build a :class:`RuleSet` from an open TSV file object."""
    rows = _read_rows(handle)
    if not rows:
        raise RuleError("the rule table is empty")
    known = frozenset(c for r in rows for c in ud.normalize("NFC", r["Latin"] + r["Regexp"]) if ord(c) > 127)
    return RuleSet(_build_groups(rows), tuple(rows), known)


@lru_cache(maxsize=None)
def load_rules(path: str | None = None) -> RuleSet:
    """The bundled v2 table, or the TSV at ``path``.  Cached: the table is parsed once."""
    if path is None:
        source = resources.files("aljamiagen").joinpath("data", DEFAULT_TABLE)
    else:
        source = Path(path)
    with source.open(encoding="utf-8", newline="") as handle:
        return parse_rules(handle)
