"""Code-switching evaluation (qualitative + quantitative) for T5-family adapters.

Targets only examples whose reference contains exactly one *...* span (two asterisks).
A reference with a single asterisk is ignored. Detection metric: the model detects the
code-switched span iff its output contains at least two asterisks; exactly one asterisk in
the output is a failure. Precision/recall are computed over the whole file (references with
two asterisks are positives, the rest negatives). Targeted examples are printed.

Adapters are passed as --adapter name=path (repeatable). Names containing "correct" use the
rule-based draft in the input (abjad + TAB + draft), like the *_correct training scripts.

Example:
    python -u -m transaljam code-switching --data data/synthetic/test.tsv --data data/ground_truth/ood_test.tsv \
        --adapter byt5=byt5-aljamie --adapter byt5-correct=byt5-correct-aljamie \
        --adapter mt5=mt5-aljamie --adapter mt5-correct=mt5-correct-aljamie
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

from . import paths
from .data import read_tsv

ASTERISK_RE = re.compile(r"\*[^*]*\*")


def with_draft(src):
    from aljamiagen.baselines.rulebase import arabic_to_latin
    return src + chr(9) + unicodedata.normalize("NFD", arabic_to_latin(src))


def load_model(adapter_path, base_default, device):
    adapter = Path(adapter_path)
    if adapter.is_file():
        adapter = adapter.parent
    peft_cfg = json.load(open(adapter / "adapter_config.json"))
    base_name = peft_cfg.get("base_model_name_or_path", base_default)
    tok = AutoTokenizer.from_pretrained(adapter)
    base = AutoModelForSeq2SeqLM.from_pretrained(base_name).to(device)
    model = PeftModel.from_pretrained(base, str(adapter)).to(device).eval()
    return tok, model


@torch.no_grad()
def run_adapter(name, path, pairs, device, beams, show, use_draft):
    tok, model = load_model(path, "google/byt5-small", device)
    tp = fp = fn = 0
    printed = 0
    for s, t in pairs:
        inp = with_draft(s) if use_draft else s
        ref_pos = t.count("*") == 2
        inputs = tok(inp, return_tensors="pt").to(device)
        cap = max(16, len(unicodedata.normalize("NFD", inp).encode()) + 20)
        out = model.generate(**inputs, num_beams=beams, max_new_tokens=cap, early_stopping=True)
        hyp = tok.decode(out[0], skip_special_tokens=True)
        n_ast = hyp.count("*")
        hyp_pos = n_ast >= 2          # one asterisk = detection failure
        if ref_pos and hyp_pos:
            tp += 1
        elif hyp_pos:
            fp += 1
        elif ref_pos:
            fn += 1
        if ref_pos and printed < show:
            printed += 1
            ok = "OK" if hyp_pos else "FAIL"
            print(f"[{name}] {ok} (asterisks in hyp: {n_ast})\n  src: {s}\n  ref: {t}\n  hyp: {hyp}")
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    print(f"== {name} ({'with draft' if use_draft else 'plain'}): "
          f"precision {prec:.4f} | recall {rec:.4f} | TP {tp} FP {fp} FN {fn} "
          f"({tp + fn} refs with a *span*)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", default=None,
                help="TSV corpus to evaluate (repeatable; default: data/ground_truth/ood_test.tsv). Use the test set and/or the OOD corpus")
    ap.add_argument("--adapter", action="append", default=[],
                    help="name=path, repeatable; names containing 'correct' use the rule-based draft input")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--n", type=int, default=0, help="max pairs (0 = all)")
    ap.add_argument("--show", type=int, default=20, help="targeted examples printed per adapter")
    a = ap.parse_args(argv)

    corpora = a.data or [str(paths.GROUND_TRUTH)]
    for data_path in corpora:
        pairs = read_tsv(data_path)
        if a.n:
            pairs = pairs[: a.n]
        targeted = sum(1 for _, t in pairs if t.count("*") == 2)
        skipped = sum(1 for _, t in pairs if t.count("*") == 1)
        print(f"\n### corpus {data_path}: {len(pairs)} pairs, {targeted} with one *span* (evaluated), "
              f"{skipped} with a single * (ignored)")
        for spec in a.adapter:
            name, _, path = spec.partition("=")
            run_adapter(f"{name} @ {Path(data_path).name}", path, pairs, a.device, a.beams, a.show,
                        use_draft="correct" in name)


if __name__ == "__main__":
    main()
