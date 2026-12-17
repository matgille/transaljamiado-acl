"""Transliterate new aljamiado text with one of the trained models: a Python API and a command line.

Python::

    from transaljam.annotate import Transliterator
    t = Transliterator.from_pretrained("byt5-augmented-dual")          # downloads from the Hub the first time
    t.transliterate(["اَشْذَاشَارْاُنَ مُرْتَازِنَ"])                       # ['as ḏe ser una mortezina']
    Transliterator.from_pretrained("models/rnn-augmented/best.pt")     # a local checkpoint or adapter directory
    Transliterator.from_pretrained("byt5-augmented", precision="int8") # quantised, see results/tables/quantization.tsv

Command line (one line per text; a TSV works too, the Arabic is read from ``--column`` and the Latin is appended)::

    python -m transaljam transliterate --model byt5-augmented-dual --input lines.txt --out annotated.tsv
    echo "اُنَ" | python -m transaljam transliterate --model rnn-augmented-dual --format latin
    python -m transaljam transliterate --model rnn-augmented --text "اُنَ"

``--model`` is a name of ``src/transaljam/models.tsv`` (``byt5-augmented-dual``, ``mt5-original``, ``rnn-augmented``, ...; fetched from
``<--org>/transaljamiado-<family>/<variant>`` on the Hugging Face Hub), a Hub repository with ``--variant``, or a local directory /
checkpoint.  Whether the model reads the rule-based draft (dual input) is read from the model itself: nothing to specify.
"""
import argparse
import contextlib
import csv
import json
import sys
from pathlib import Path

from .data import one_line

DEFAULT_ORG = "ponteineptique"
PRECISIONS = ("fp32", "bf16", "fp16", "int8", "bnb-int8", "nf4")


def registry():
    """{local name: row} of ``models.tsv`` (name, Hub repository, variant, system id, kind)."""
    with open(Path(__file__).with_name("models.tsv"), encoding="utf-8", newline="") as handle:
        return {row["local"]: row for row in csv.DictReader(handle, delimiter="\t")}


def resolve(source, variant=None, org=DEFAULT_ORG):
    """The local path of ``source``: a directory/file as is, otherwise a model of the Hub (downloaded, cached)."""
    path = Path(source)
    if path.exists():
        return path
    rows = registry()
    if source in rows:
        repo, variant = f"{org}/{rows[source]['hf_repo']}", rows[source]["variant"]
    elif "/" in source and variant:
        repo = source
    else:
        raise SystemExit(f"unknown model {source!r}: a path, one of {sorted(rows)}, or <org>/<repo> with --variant")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=[f"{variant}/*"])) / variant


def checkpoint_of(path):
    """The weights file of a byte-RNN directory (best.pt, else average.pt), or None when the directory is a seq2seq adapter."""
    if path.is_file():
        return path
    for name in ("best.pt", "average.pt"):
        if (path / name).exists():
            return path / name
    return None


class Transliterator:
    """Arabic-script lines -> Latin lines, with any model of the paper.  Build it with ``from_pretrained``."""

    def __init__(self, kind, model, device, tokenizer=None, dual=False, precision="fp32", name=""):
        self.kind, self.model, self.device, self.tokenizer = kind, model, device, tokenizer
        self.dual, self.precision, self.name = dual, precision, name

    @classmethod
    def from_pretrained(cls, source, variant=None, org=DEFAULT_ORG, precision="fp32", device=None, base=None):
        """``source``: model name (see ``registry()``), Hub repository + ``variant``, or a local directory / checkpoint file.

        ``precision``: fp32, bf16, fp16, int8 (dynamic, CPU), and for ByT5/mT5 bnb-int8 / nf4 (bitsandbytes, GPU or CPU)."""
        import torch
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
        path = resolve(source, variant, org)
        checkpoint = checkpoint_of(path)
        if checkpoint is None:
            from .seq2seq import load_adapter
            model, tokenizer, draft = load_adapter(path, base, device, precision)
            return cls("seq2seq", model, next(model.parameters()).device, tokenizer, draft, precision, str(source))
        from .rnn.model import Seq2Seq
        if precision in ("bnb-int8", "nf4"):
            raise ValueError("bitsandbytes precisions are for ByT5/mT5 only")
        device = torch.device("cpu" if precision == "int8" else (device or ("cuda" if torch.cuda.is_available() else "cpu")))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        dual = "kind" in state                                              # only the dual-input model has the source-kind embedding
        model = Seq2Seq(dual=dual)
        model.load_state_dict(state)
        if precision == "bf16":
            model = model.to(torch.bfloat16)
        elif precision == "fp16":
            model = model.half()
        elif precision == "int8":
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear, torch.nn.LSTM, torch.nn.LSTMCell}, dtype=torch.qint8)
        return cls("rnn", model.to(device).eval(), device, None, dual, precision, str(source))

    def transliterate(self, lines, beams=5, batch=16):
        """The Latin transliteration of every Arabic-script line (same order; an empty line gives an empty line)."""
        lines = list(lines)
        todo = [i for i, line in enumerate(lines) if line.strip()]
        done = {}
        if self.kind == "seq2seq":
            from .seq2seq import transliterate
            hyps = transliterate(self.model, self.tokenizer, [lines[i] for i in todo], self.dual, beams, batch, self.device)
        else:
            hyps = self._rnn([lines[i] for i in todo], beams, batch)
        done.update(zip(todo, hyps))
        return [done.get(i, "") for i in range(len(lines))]

    def _rnn(self, lines, beams, batch):
        import torch
        from .rnn.model import decode_ids
        from .rnn.train import collate
        from aljamiagen.baselines.rulebase import arabic_to_latin
        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))        # length-bucketed, like the evaluation
        out = {}
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            rows = [(lines[i], "") for i in idx]
            if self.dual:
                rows = [(lines[i], "", arabic_to_latin(lines[i]).strip() or "-") for i in idx]
            src, sl, _, _, *rb = collate(rows, self.device)
            with torch.no_grad():
                ids = self.model.decode(src, sl, *rb, beam=beams, max_len=min(511, int(sl.max()) + 40))
            out.update({i: decode_ids(x) for i, x in zip(idx, ids)})
        return [out[i] for i in range(len(lines))]

    __call__ = transliterate

    def size_bytes(self):
        """Size of the weights as deployed: the adapter counts as merged (its LoRA matrices are left out), a dynamically
        quantised model is measured on its serialised state (its packed int8 weights are not parameters)."""
        import io
        import torch
        if self.precision == "int8":
            buffer = io.BytesIO()
            torch.save(self.model.state_dict(), buffer)
            return buffer.tell()
        total = sum(p.numel() * p.element_size() for n, p in self.model.named_parameters() if "lora_" not in n)
        return total + sum(b.numel() * b.element_size() for n, b in self.model.named_buffers() if "lora_" not in n)


def read_lines(args):
    if args.text is not None:
        return [args.text]
    handle = sys.stdin if args.input == "-" else open(args.input, encoding="utf-8")
    with handle:
        return [line.rstrip("\n") for line in handle]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model name (src/transaljam/models.tsv), Hub repository (+ --variant) or local path")
    ap.add_argument("--variant", default=None, help="sub-folder of a Hub repository (original, augmented, original-dual, augmented-dual)")
    ap.add_argument("--org", default=DEFAULT_ORG, help="Hub user or organisation of the named models")
    ap.add_argument("--precision", choices=PRECISIONS, default="fp32")
    ap.add_argument("--base", default=None, help="ByT5/mT5 base model, e.g. a local copy for offline use")
    ap.add_argument("--device", default=None)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", help="one text on the command line")
    src.add_argument("--input", default="-", help="file with one text per line, or a TSV; '-' = standard input")
    ap.add_argument("--column", type=int, default=1, help="1-based column of the Arabic text in a TSV (default 1)")
    ap.add_argument("--header", action="store_true", help="the first line is a header: kept, a 'latin' column is added")
    ap.add_argument("--format", choices=["tsv", "latin", "jsonl"], default="tsv",
                    help="tsv: the input line + TAB + the Latin; latin: the Latin only; jsonl: {source, latin}")
    ap.add_argument("--out", default="-")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args(argv)
    rows = [line.split("\t") for line in read_lines(a)]
    head = rows.pop(0) if a.header and rows else None
    sources = [r[a.column - 1] if len(r) >= a.column else "" for r in rows]
    model = Transliterator.from_pretrained(a.model, a.variant, a.org, a.precision, a.device, a.base)
    print(f"{a.model} ({model.kind}{', dual input' if model.dual else ''}, {a.precision}): {len(sources)} lines", file=sys.stderr)
    hyps = model.transliterate(sources, a.beams, a.batch)
    with contextlib.ExitStack() as stack:
        out = sys.stdout if a.out == "-" else stack.enter_context(open(a.out, "w", encoding="utf-8"))
        if head is not None and a.format == "tsv":
            out.write("\t".join(head + ["latin"]) + "\n")
        for row, source, hyp in zip(rows, sources, hyps):
            if a.format == "latin":
                out.write(one_line(hyp) + "\n")
            elif a.format == "jsonl":
                out.write(json.dumps({"source": source, "latin": hyp}, ensure_ascii=False) + "\n")
            else:
                out.write("\t".join(row + [one_line(hyp)]) + "\n")


if __name__ == "__main__":
    main()
