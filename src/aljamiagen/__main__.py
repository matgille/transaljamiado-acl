"""``python -m aljamiagen augment [FILE.txt] [--enrich] [--arabic] [--arabize] [--noise]`` (what the augmentation adds to the baseline),
``python -m aljamiagen cer [FILE.tsv]`` (CER of both directions on the dev data) and
``python -m aljamiagen speed [FILE.txt] [--lines]`` (time line by line and Latin -> Arabic -> Latin loss)."""
import argparse

from .dev import DEV_FILE, SPEED_FILE, read_dev, report, speed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aljamiagen")
    parser.add_argument("command", choices=["cer", "speed", "augment"])
    parser.add_argument("path", nargs="?", help="cer: dev TSV; speed: one Latin text per line")
    parser.add_argument("--lines", action="store_true", help="speed: print the time of every line")
    parser.add_argument("--enrich", action="store_true", help="augment: scribal letters in the Latin (ḏ ḍ ṭ ḥ ḫ ʿa q ī ō ū)")
    parser.add_argument("--arabic", action="store_true", help="augment: Arabic passages with their transliteration between *...*")
    parser.add_argument("--arabize", action="store_true", help="augment: s -> ṣ, t -> ṯ, z -> ẓ at low rates")
    parser.add_argument("--bare-arabic", type=float, default=0.1, help="augment: share of excerpts whose Arabic passages have no vowels")
    parser.add_argument("--noise", action="store_true", help="augment: then apply noise.noisify (glued words, harakat drop, spaces)")
    parser.add_argument("--seed", type=int, default=0, help="augment: seed of the whole run")
    parser.add_argument("--show", type=int, default=5, help="augment: number of lines printed")
    args = parser.parse_args(argv)
    if args.command == "augment":
        return _augment(args)
    if args.command == "speed":
        return _speed(args.path or SPEED_FILE, args.lines)
    pairs = read_dev(args.path or DEV_FILE)
    print(f"{len(pairs)} lines")
    for direction, scores in report(pairs).items():
        print(f"{direction:16s} CER with diacritics {scores['diacritics']:.3f}   without {scores['plain']:.3f}")


def _augment(args) -> None:
    from .augment import demo
    with open(args.path or SPEED_FILE, encoding="utf-8") as handle:
        lines = [line for line in handle.read().split("\n") if line.strip()]
    demo.run(lines, shown=args.show, noise=args.noise, seed=args.seed, enrich=args.enrich, arabic=args.arabic,
             arabize=args.arabize, bare_arabic=args.bare_arabic)


def _speed(path, every_line: bool = False) -> None:
    result = speed(path)
    print(f"{result['texts']} texts, {result['latin_chars']} Latin chars -> {result['arabic_chars']} Arabic chars"
          f"   (rule table load {result['rule_load_ms']:.1f} ms)")
    for direction in ("latin_to_abjad", "arabic_to_latin"):
        s = result[direction]
        print(f"{direction:16s} per text: mean {s['mean_ms']:.3f} ms  median {s['median_ms']:.3f}  "
              f"p95 {s['p95_ms']:.3f}  max {s['max_ms']:.3f}   {s['chars_per_s']:,.0f} chars/s")
    forward, backward = result["latin_to_abjad"], result["arabic_to_latin"]
    print(f"line by line, whole file: {forward['total_ms']:.1f} ms Latin -> Arabic + {backward['total_ms']:.1f} ms Arabic -> Latin")
    order = sorted(range(result["texts"]), key=lambda i: -forward["per_line_ms"][i])
    for i in (order if every_line else order[:3]):
        text = result["lines"][i]
        print(f"  line {i + 1:3d} ({len(text):3d} chars)  {forward['per_line_ms'][i]:.3f} ms -> Arabic  "
              f"{backward['per_line_ms'][i]:.3f} ms -> Latin   {text[:40]}")
    loss = result["round_trip_cer"]
    print(f"round trip Latin -> Arabic -> Latin: CER with diacritics {loss['diacritics']:.3f}   without {loss['plain']:.3f}")
    for cer, line in result["worst_lines"]:
        print(f"  worst {cer:.2f}  {line}")


if __name__ == "__main__":
    main()
