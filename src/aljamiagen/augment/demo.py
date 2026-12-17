"""``python -m aljamiagen augment``: what the options add to the baseline, line by line and in total."""
import re
from collections import Counter

from ..noise import make_rng, noisify
from . import make_pair

SPECIAL = "ḏḍṭṣẓṯḥḫʿīōū"


def counts(latin_targets: list) -> Counter:
    """Special letters and Arabic passages (``*...*``) of a list of Latin targets."""
    total = Counter()
    for line in latin_targets:
        total.update(c for c in line if c in SPECIAL)
        total["q"] += len(re.findall("q(?!u)", line))                        # ڧ (qasa, quando is not told apart from qu-)
        total["ü (qü)"] += line.count("qü")
        total["*passages*"] += line.count("*") // 2
    return total


def run(lines: list, *, shown: int, noise: bool, seed: int, **options) -> None:
    rng = make_rng(seed)
    baseline, augmented = [], []
    for i, line in enumerate(lines):
        base = make_pair(line)
        aug = make_pair(line, seed=rng, **options)
        if noise:
            noisy = noisify(aug[0], lambda _: aug[1], seed=rng)
            aug = (noisy["osp"], noisy["abj"]) if noisy else None          # None: Latin and abjad did not align
        baseline.append(base)
        augmented.append(aug)
        if i < shown:
            print(f"line {i + 1}")
            print(f"  baseline   latin {base[0]}\\n             abjad {base[1]}".replace("\\n", "\n"))
            print("  augmented  " + ("(dropped by noisify: Latin and abjad do not align)" if aug is None
                                    else f"latin {aug[0]}\n             abjad {aug[1]}"))
    kept = [a for a in augmented if a]
    before, after = counts([b[0] for b in baseline]), counts([a[0] for a in kept])
    print(f"\n{len(lines)} lines, options {options}, noise {'on' if noise else 'off'}, seed {seed}"
          + (f", {len(lines) - len(kept)} dropped by noisify" if noise else ""))
    print(f"{'':12s}" + "".join(f"{c:>8s}" for c in [*SPECIAL, "q", "ü (qü)", "*passages*"]))
    for name, c in (("baseline", before), ("augmented", after)):
        print(f"{name:12s}" + "".join(f"{c[k]:8d}" for k in [*SPECIAL, "q", "ü (qü)", "*passages*"]))
