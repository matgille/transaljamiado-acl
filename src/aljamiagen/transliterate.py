"""Latin transliteration -> aljamiado (Arabic script): the forward direction."""
import random
import re

from .normalize import clean_latin, mixed_form
from .rules import Group, RuleSet, load_rules


def _choose(group: Group, rng: random.Random | None) -> str:
    if rng is None:
        return group.default.abjad
    return rng.choices(group.options, weights=[o.prob for o in group.options])[0].abjad


def _apply(group: Group, text: str, rng: random.Random | None) -> str:
    return group.pattern.sub(lambda match: match.expand(_choose(group, rng)), text)


def latin_to_abjad(latin: str, *, sample: bool = False, seed: int | None = None,
                   rules: RuleSet | str | None = None) -> str:
    """Convert Latin text (one or several lines) to aljamiado.

    sample  False -> most probable option of every rule (deterministic);
            True  -> weighted random draw per match.
    seed    makes ``sample=True`` reproducible.
    rules   a :class:`RuleSet`, a path to a TSV, or None for the bundled v2 table.

    Each line is converted on its own.  The rules are applied as an ordered ``re.sub`` pipeline on the
    evolving text, exactly as written in the table (no padding of the line).
    """
    if not isinstance(rules, RuleSet):
        rules = load_rules(rules)
    rng = random.Random(seed) if sample else None
    return "\n".join(_convert_line(line, rules, rng) for line in latin.split("\n"))


def _convert_line(line: str, rules: RuleSet, rng: random.Random | None) -> str:
    text = clean_latin(line, rules.known)
    for group in rules.groups:
        text = _apply(group, text, rng)
    return mixed_form(re.sub(r" +", " ", text).strip())   # Arabic marks in canonical order
