"""Inference adapter for the ByT5 LoRA model (Arabic script -> Latin) and its evaluation.

* ``ByT5Adapter``: ``google/byt5-small`` + LoRA, beam search (the plain, non-draft input; see ``transaljam.seq2seq``
  for the full train/test pipeline of ByT5 and mT5, with or without the rule-based draft).

``torch``, ``transformers`` and ``peft`` are imported inside the class, so the package stays standard-library
only until a model is loaded.  Usage (in an environment that has them)::

    python -m aljamiagen.baselines.lora byt5 --adapter DIR            # the 39 dev lines
    python -m aljamiagen.baselines.lora byt5 --adapter DIR --set test.tsv --limit 200 --out hyps.tsv

Scores ignore diacritics (all combining marks), case and spaces; the version with diacritics is printed too.
"""
import argparse
import csv
import json
import sys
import time
import unicodedata as ud
from pathlib import Path

from .. import metrics
from ..dev import read_dev
from .rulebase import arabic_to_latin


def byte_budget(reference: str, extra: int) -> int:
    """Generation cap used by the training scripts: bytes of the NFD reference plus a margin."""
    return len(ud.normalize("NFD", reference).encode("utf-8")) + extra


def read_pairs(path, header: bool = False) -> list:
    """``(arabic, latin)`` rows of a transaljam TSV (``arabic<TAB>latin[<TAB>...]``), empty rows dropped."""
    pairs = []
    with open(path, encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        if header:
            next(rows, None)
        for row in rows:
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                pairs.append((row[0].strip(), row[1].strip()))
    return pairs


def lowered(text: str) -> str:
    return text.lower().replace("*", "")


def purge(arabic: str, letters: str) -> str:
    """The Arabic without the given letters, each with the marks (harakat, shadda...) that follow it."""
    out, skipping = [], False
    for char in ud.normalize("NFD", arabic):
        if char in letters:
            skipping = True
        elif skipping and ud.combining(char):
            continue
        else:
            skipping = False
            out.append(char)
    return "".join(out)


def has_arabic(reference: str) -> bool:
    return "*" in reference


def scores(hypotheses: list, references: list) -> dict:
    """Micro CER: ``plain`` ignores diacritics and case (the headline), ``marks`` keeps diacritics, ``cased`` keeps both."""
    low = [(lowered(h), lowered(r)) for h, r in zip(hypotheses, references)]
    result = {"plain": metrics.corpus_cer(low, False), "marks": metrics.corpus_cer(low, True),
              "cased": metrics.corpus_cer(list(zip(hypotheses, references)), True)}
    if any(map(has_arabic, references)):       # references quote Arabic between ``*``
        starred = [(h.lower(), r.lower()) for h, r in zip(hypotheses, references)]
        result["no_arabic_chars"] = metrics.corpus_cer_masked(starred, False)
        clean = [pair for pair, r in zip(low, references) if not has_arabic(r)]
        result["no_arabic_lines"] = metrics.corpus_cer(clean, False) if clean else float("nan")
        result["clean_lines"] = len(clean)
    return result


class ByT5Adapter:
    """``google/byt5-small`` with a LoRA adapter; input is the Arabic text as is, no task prefix."""

    def __init__(self, adapter: str, device: str | None = None, beams: int = 5):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        adapter = Path(adapter)
        base = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.beams = beams
        self.tokenizer = AutoTokenizer.from_pretrained(adapter)
        model = AutoModelForSeq2SeqLM.from_pretrained(base).to(self.device)
        self.model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().eval()

    def convert(self, arabic: str, max_bytes: int | None = None) -> str:
        import torch
        inputs = self.tokenizer(arabic, return_tensors="pt").to(self.device)
        cap = max_bytes or max(16, 2 * len(arabic.encode("utf-8")))
        with torch.no_grad():
            out = self.model.generate(**inputs, num_beams=self.beams, max_new_tokens=cap, early_stopping=True)
        return ud.normalize("NFC", self.tokenizer.decode(out[0], skip_special_tokens=True))


def write_hypotheses(path, hypotheses: list) -> None:
    """TSV ``line<TAB>latin``, the format of ``cache/claude_agent_zero.tsv``."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("line\tlatin\n")
        for i, text in enumerate(hypotheses, 1):
            handle.write(f"{i}\t{' '.join(text.split())}\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aljamiagen.baselines.lora")
    parser.add_argument("model", choices=["byt5"])
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--set", default="dev", help="'dev' (the 39 manuscript lines) or a transaljam TSV (arabic<TAB>latin)")
    parser.add_argument("--header", action="store_true", help="the TSV has a header row")
    parser.add_argument("--limit", type=int, help="first N rows only")
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--out", help="write the hypotheses (TSV line<TAB>latin)")
    parser.add_argument("--purge", default="", help="letters removed from the Arabic source (with their marks), e.g. ه")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    if args.set == "dev":
        pairs = list(read_dev())            # the references keep their `*` (scores() lower-cases and masks them)
    else:
        pairs = read_pairs(args.set, args.header)
    pairs = pairs[:args.limit]
    if args.purge:
        pairs = [(purge(source, args.purge), reference) for source, reference in pairs]
    adapter = ByT5Adapter(args.adapter, beams=args.beams)
    extra = 16
    hypotheses, seconds = [], []
    for i, (source, reference) in enumerate(pairs, 1):
        start = time.perf_counter()
        hypotheses.append(adapter.convert(source, byte_budget(reference, extra)))
        seconds.append(time.perf_counter() - start)
        print(f"  [{i}/{len(pairs)}] {seconds[-1]:.1f} s", file=sys.stderr, flush=True)
    references = [reference for _, reference in pairs]
    print(f"{len(pairs)} rows from {args.set}, {args.model} {args.adapter}")
    systems = {args.model: hypotheses, "rulebase": [arabic_to_latin(source) for source, _ in pairs]}
    for name, texts in systems.items():
        s = scores(texts, references)
        print(f"{name:10s} CER without diacritics {s['plain']:.3f}   with {s['marks']:.3f}   with case {s['cased']:.3f}")
        if "no_arabic_chars" in s:
            print(f"{'':10s} without diacritics, Arabic *...* not scored {s['no_arabic_chars']:.3f}   "
                  f"only the {s['clean_lines']} lines without Arabic {s['no_arabic_lines']:.3f}")
    print(f"time per row: mean {sum(seconds) / len(seconds):.2f} s  max {max(seconds):.2f} s")
    if args.out:
        write_hypotheses(args.out, hypotheses)
    if args.show:
        for i, (h, r) in enumerate(zip(hypotheses, references), 1):
            print(f"  {i:4d} hyp {h}\n{'':6s}ref {r}")


if __name__ == "__main__":
    main()
