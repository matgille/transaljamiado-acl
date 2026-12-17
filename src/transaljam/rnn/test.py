"""Evaluate the byte-level RNN (``transaljam.rnn.train``) on a TSV: CER, WER, space error rate, confusion matrix.

    python -m transaljam rnn-test --weights models/rnn-aug/best.pt --tsv data/ground_truth/ood_test.tsv --beam 5 --out hyp.tsv

--purge removes letters (only the letters, not their marks) from the Arabic source; --out writes ``line<TAB>latin``, the
format of ``results/hypotheses``.  Add ``--dual`` for a model trained with ``--dual``.
"""
import argparse

import torch

from .. import paths
from ..data import one_line, read_tsv
from ..metrics import corpus_cer, print_report
from .model import Seq2Seq
from .train import add_rulebase, evaluate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tsv", default=str(paths.GROUND_TRUTH))
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--purge", default="", help="letters removed from the Arabic source")
    ap.add_argument("--dual", action="store_true", help="model trained with --dual (rule-based second source, computed here)")
    ap.add_argument("--confusion", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    pairs = [("".join(c for c in s if c not in a.purge), t) for s, t in read_tsv(a.tsv)]
    if a.dual:                                    # the rule-based source is computed from the (purged) Arabic
        pairs = add_rulebase(pairs)
    model = Seq2Seq(dual=a.dual).to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device))
    _, cer, hyps = evaluate(model, pairs, device, beam=a.beam, size=32)
    print(f"== RNN {a.weights} on {a.tsv} ({len(pairs)} lines, beam {a.beam}, purge {a.purge!r}): dev metric CER {cer:.4f}")
    print_report(list(zip(hyps, [r[1] for r in pairs])), a.confusion)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("line\tlatin\n")
            for n, h in enumerate(hyps, 1):
                f.write(f"{n}\t{one_line(h)}\n")


if __name__ == "__main__":
    main()
