"""ByT5 and mT5 LoRA adapters for Arabic script -> Latin: training, testing, single-line prediction.

One module for the four models of the paper (``--model byt5|mt5``, with or without ``--draft``):

    plain    input = <abjad>                                              ByT5 / mT5 (original or augmented data)
    --draft  input = <abjad> TAB <rule-based transliteration, NFD>        "dual input": the rulebase draft is part of the input
             the target is never touched; the draft comes from ``aljamiagen.baselines.rulebase.arabic_to_latin``

    python -m transaljam seq2seq train   --model byt5 --train data/augmented/train.tsv --dev data/augmented/dev.tsv --out models/byt5-aug
    python -m transaljam seq2seq train   --model mt5 --draft --train ... --dev ... --out models/mt5-aug-draft
    python -m transaljam seq2seq test    --adapter models/byt5-aug --tsv data/ground_truth/ood_test.tsv --n 823 --out hyps.tsv
    python -m transaljam seq2seq predict --adapter models/byt5-aug --text "…"

The sequences are limited to 511 tokens (bytes for ByT5) for the source and the target; with ``--draft`` the source limit is 1024,
as the draft adds about 120 bytes.  Training evaluates the dev set every epoch with a greedy dev CER (``transaljam.metrics``) and
keeps the checkpoint with the lowest dev CER; testing uses a beam of 5.  ``task.json`` of the output directory records the base
model and whether the adapter expects the draft, so ``test`` needs no flag.
"""
import argparse
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

from . import paths
from .data import one_line, read_tsv
from .metrics import corpus_cer, print_report

MAX_SOURCE = 511
MAX_SOURCE_DRAFT = 1024
MAX_TARGET = 511
BASES = {"byt5": "google/byt5-small", "mt5": "google/mt5-small"}


# ---------------------------------------------------------------------------------------------------------------------
# Input format (no torch needed)
# ---------------------------------------------------------------------------------------------------------------------
def with_draft(source):
    """Arabic + TAB + rule-based transliteration (NFD): the input of the dual-input models."""
    try:
        from aljamiagen.baselines.rulebase import arabic_to_latin
    except ImportError as error:                                    # pragma: no cover
        raise SystemExit(f"the rule-based draft needs the aljamiagen package (pip install -e .): {error}")
    return source + chr(9) + unicodedata.normalize("NFD", arabic_to_latin(source))


def build_sources(sources, draft):
    return [with_draft(s) for s in sources] if draft else list(sources)


def max_source(draft):
    return MAX_SOURCE_DRAFT if draft else MAX_SOURCE


def length_cap(sources):
    """Longest generation allowed for a batch: the longest source in NFD bytes + 20 (never the reference), at most 511."""
    return min(MAX_TARGET, max(len(unicodedata.normalize("NFD", s).encode()) for s in sources) + 20)


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------
class Tee:
    """Write stdout to the console and to a log file."""
    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)
        self.files[0].flush()

    def flush(self):
        for f in self.files:
            f.flush()


def tokenized(sources, targets, tokenizer, draft, tsv_path, cache_path):
    """Tokenised dataset of a split, cached on disk and invalidated when the TSV changes."""
    from datasets import Dataset, load_from_disk
    mtime = os.path.getmtime(tsv_path)
    sidecar = Path(str(cache_path) + ".mtime")
    if Path(cache_path).exists() and sidecar.exists() and float(sidecar.read_text()) == mtime:
        ds = load_from_disk(str(cache_path))
        print(f"loaded {len(ds)} tokenized pairs from {cache_path}", flush=True)
        return ds
    limit = max_source(draft)

    def tokenize(batch):
        enc = tokenizer(batch["src"], max_length=limit, truncation=True)
        enc["labels"] = tokenizer(batch["tgt"], max_length=MAX_TARGET, truncation=True)["input_ids"]
        return enc                  # no padding here: DataCollatorForSeq2Seq pads each batch to its longest row

    print(f"tokenizing {len(sources)} pairs...", flush=True)
    ds = Dataset.from_dict({"src": sources, "tgt": targets}).map(
        tokenize, batched=True, batch_size=10_000, num_proc=8, keep_in_memory=True, remove_columns=["src", "tgt"], desc="Tokenizing")
    ds.save_to_disk(str(cache_path))
    sidecar.write_text(str(mtime))
    return ds


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")
    print(f"  GPU  : {torch.cuda.get_device_name(0)}\n  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    t0 = time.perf_counter()
    base = a.base or BASES[a.model]
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)

    train_pairs, dev_pairs = read_tsv(a.train), read_tsv(a.dev)
    suffix = ""
    if a.limit:                                          # smoke test: the first N training rows and N/8 dev rows
        train_pairs, dev_pairs, suffix = train_pairs[:a.limit], dev_pairs[:max(8, a.limit // 8)], f"_limit{a.limit}"
    print(f"Dataset sizes: train={len(train_pairs)}, dev={len(dev_pairs)}")
    tag = f"tok_{a.model}{'_draft' if a.draft else ''}"
    cache = Path(a.cache or Path(a.out) / "tok_cache")
    cache.mkdir(parents=True, exist_ok=True)
    train_ds = tokenized(build_sources([s for s, _ in train_pairs], a.draft), [t for _, t in train_pairs], tokenizer, a.draft,
                         a.train, cache / f"{tag}_{Path(a.train).parent.name}_train{suffix}")
    eval_sets = {"dev": tokenized(build_sources([s for s, _ in dev_pairs], a.draft), [t for _, t in dev_pairs], tokenizer, a.draft,
                                  a.dev, cache / f"{tag}_{Path(a.dev).parent.name}_dev{suffix}")}
    if a.ms_dev and Path(a.ms_dev).exists():             # the 39 real manuscript lines, reported every epoch (not used for selection)
        ms = read_tsv(a.ms_dev)
        ms_src = build_sources([s for s, _ in ms], a.draft)
        limit = max_source(a.draft)
        ms_ds = Dataset.from_dict({"src": ms_src, "tgt": [t for _, t in ms]}).map(
            lambda b: {**tokenizer(b["src"], max_length=limit, truncation=True),
                       "labels": tokenizer(b["tgt"], max_length=MAX_TARGET, truncation=True)["input_ids"]},
            batched=True, remove_columns=["src", "tgt"])
        eval_sets["ms"] = ms_ds
        print(f"manuscript dev: {len(ms)} lines from {a.ms_dev}", flush=True)

    if a.no_lora:
        print("LoRA disabled: full fine-tuning", flush=True)
    else:
        # every Linear module of the base model, by full name (robust to peft version differences with "all-linear")
        linear = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)})
        print(f"LoRA on {len(linear)} linear modules", flush=True)
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=linear, lora_dropout=a.dropout,
                                                 bias="none", task_type="SEQ_2_SEQ_LM"))
        model.print_trainable_parameters()

    def compute_metrics(eval_pred):
        """Dev CER of greedy decoding (``transaljam.metrics``: diacritics, case, spaces, apostrophes ignored; *Arabic* not scored)."""
        preds, labels = eval_pred
        preds = preds[0] if isinstance(preds, tuple) else preds
        pad = tokenizer.pad_token_id
        hyps = tokenizer.batch_decode([[t if t >= 0 else pad for t in row] for row in preds.tolist()], skip_special_tokens=True)
        refs = tokenizer.batch_decode([[t if t >= 0 else pad for t in row] for row in labels.tolist()], skip_special_tokens=True)
        return {"cer": corpus_cer(list(zip(hyps, refs)))}

    args = Seq2SeqTrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size, gradient_accumulation_steps=a.accum, learning_rate=a.lr, warmup_steps=a.warmup,
        lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr": 0.1 * a.lr},    # cosine decay to 10% of lr
        weight_decay=0.01, predict_with_generate=True, generation_max_length=MAX_TARGET,
        generation_num_beams=1,                                                              # greedy during training; beams at test time
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_dev_cer" if a.select_by == "cer" else "eval_dev_loss", greater_is_better=False,
        logging_steps=10, dataloader_num_workers=0, dataloader_pin_memory=True,
        bf16=torch.cuda.is_bf16_supported(), seed=a.seed, report_to="none")
    callbacks = [EarlyStoppingCallback(early_stopping_patience=a.patience)] if a.patience > 0 else []
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_sets, processing_class=tokenizer,
                             data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, padding=True),
                             compute_metrics=compute_metrics, callbacks=callbacks)
    print(f"Starting training (batch-size {a.batch_size} x accum {a.accum} = {a.batch_size * a.accum} rows/step, "
          f"lr {a.lr}, warmup {a.warmup})", flush=True)
    trainer.train(resume_from_checkpoint=True if a.resume else None)
    trainer.save_model(a.out)
    tokenizer.save_pretrained(a.out)
    json.dump({"base": base, "lora": not a.no_lora, "model": a.model, "draft": a.draft}, open(f"{a.out}/task.json", "w"))
    dt = time.perf_counter() - t0
    print(f"training finished in {dt:.1f}s ({dt / 60:.1f} min); model saved to {a.out}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Testing and prediction
# ---------------------------------------------------------------------------------------------------------------------
PRECISIONS = ("fp32", "bf16", "fp16", "int8", "bnb-int8", "nf4")


def load_adapter(adapter, base=None, device=None, precision="fp32"):
    """(model, tokenizer, draft) of a trained directory.  Older adapters have no ``draft`` key: their directory name decides.

    ``precision``: fp32 (the paper), bf16 / fp16 (the weights are cast), int8 (the adapter is merged, then dynamic int8 quantisation
    of the linear layers, CPU only), bnb-int8 / nf4 (bitsandbytes 8-bit / 4-bit base weights under the LoRA, on the GPU or the CPU)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    adapter = Path(adapter)
    if adapter.is_file():
        adapter = adapter.parent
    task = json.load(open(adapter / "task.json")) if (adapter / "task.json").exists() else {}
    config = json.load(open(adapter / "adapter_config.json")) if (adapter / "adapter_config.json").exists() else {}
    base_name = base or task.get("base") or config.get("base_model_name_or_path") or BASES["byt5"]
    draft = task.get("draft", "correct" in adapter.resolve().name.lower())
    device = "cpu" if precision == "int8" else (device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    if precision.startswith("bnb") or precision == "nf4":
        from transformers import BitsAndBytesConfig
        config = (BitsAndBytesConfig(load_in_8bit=True) if precision == "bnb-int8" else
                  BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
        model = AutoModelForSeq2SeqLM.from_pretrained(base_name, quantization_config=config, device_map={"": device})
        model = PeftModel.from_pretrained(model, str(adapter)) if task.get("lora", True) else model
        return model.eval(), tokenizer, draft
    model = AutoModelForSeq2SeqLM.from_pretrained(base_name).to(device)
    if task.get("lora", True):
        model = PeftModel.from_pretrained(model, str(adapter)).to(device)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(adapter)).to(device)
    if precision in ("bf16", "fp16", "int8") and hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()                                # the adapter is folded into the weights
    if precision in ("bf16", "fp16"):
        model = model.to(torch.bfloat16 if precision == "bf16" else torch.float16)
    elif precision == "int8":
        model = torch.ao.quantization.quantize_dynamic(model.float().cpu(), {torch.nn.Linear}, dtype=torch.qint8)
    return model.eval(), tokenizer, draft


def transliterate(model, tokenizer, sources, draft, beams=5, batch=16, device=None):
    """Latin hypotheses of Arabic ``sources`` (the draft is added here when the adapter expects it)."""
    import torch
    device = device or next(model.parameters()).device
    texts = build_sources(sources, draft)
    out = []
    for k in range(0, len(texts), batch):
        chunk = texts[k:k + batch]
        inputs = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_source(draft)).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, num_beams=beams, max_new_tokens=length_cap(sources[k:k + batch]), early_stopping=True)
        out += tokenizer.batch_decode(generated, skip_special_tokens=True)
    return out


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def space_cer(ref, hyp):
    """CER computed only on space positions (1 = space, 0 = other)."""
    rb = "".join("1" if c == " " else "0" for c in ref)
    hb = "".join("1" if c == " " else "0" for c in hyp)
    return levenshtein(rb, hb) / max(len(rb), 1)


def test(a):
    pairs = read_tsv(a.tsv)[: a.n]
    if a.purge:                                   # the letters only, as ``rnn-test --purge`` and the "purged" rows of the table
        pairs = [("".join(c for c in s if c not in a.purge), t) for s, t in pairs]
    model, tokenizer, draft = load_adapter(a.adapter, a.base, a.device)
    print(f"evaluating {len(pairs)} pairs from {a.tsv} (input: {'abjad + rule-based draft' if draft else 'abjad'})")
    hyps = transliterate(model, tokenizer, [s for s, _ in pairs], draft, a.beams, a.batch)
    tot_cer = tot_wer = tot_seg = 0.0
    exact = 0
    for i, ((s, t), hyp) in enumerate(zip(pairs, hyps)):
        ref = unicodedata.normalize("NFC", t)
        c = levenshtein(ref, hyp) / max(len(ref), 1)
        w = levenshtein(ref.split(), hyp.split()) / max(len(ref.split()), 1)
        sg = space_cer(ref, hyp)
        tot_cer, tot_wer, tot_seg, exact = tot_cer + c, tot_wer + w, tot_seg + sg, exact + (hyp == ref)
        if i < a.show:
            print(f"[{i}] CER {c:.3f} WER {w:.3f} seg {sg:.3f}\n  src: {s}\n  ref: {ref}\n  hyp: {hyp}")
    n = len(pairs)
    print(f"== seq2seq {a.adapter}: raw CER {tot_cer / n:.4f} | WER {tot_wer / n:.4f} | seg-CER {tot_seg / n:.4f} | exact {exact}/{n}")
    print(f"== dev metric (no diacritics/case/spaces/apostrophes, *Arabic* not scored): CER {corpus_cer(list(zip(hyps, [t for _, t in pairs]))):.4f}")
    print_report(list(zip(hyps, [t for _, t in pairs])), a.confusion)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("line\tlatin\n")
            for k, h in enumerate(hyps, 1):
                f.write(f"{k}\t{one_line(h)}\n")


def predict(a):
    model, tokenizer, draft = load_adapter(a.adapter, a.base, a.device)
    lines = [a.text] if a.text else [l.rstrip("\n") for l in open(a.file, encoding="utf-8")]
    for line, hyp in zip(lines, transliterate(model, tokenizer, lines, draft, a.beams)):
        print(f"{line}\t{hyp}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=sorted(BASES), required=True)
    t.add_argument("--base", default=None, help="base model (default: google/byt5-small or google/mt5-small)")
    t.add_argument("--draft", action="store_true", help="dual input: abjad TAB rule-based draft (source limit 1024)")
    t.add_argument("--train", required=True, help="training TSV (abjad<TAB>latin)")
    t.add_argument("--dev", required=True, help="synthetic dev TSV: selects the checkpoint (dev CER)")
    t.add_argument("--ms-dev", default=str(paths.DEV_MANUSCRIPT), help="manuscript dev lines, evaluated every epoch, never used for selection")
    t.add_argument("--out", required=True)
    t.add_argument("--cache", default=None, help="directory of the tokenised caches (default: <out>/tok_cache)")
    t.add_argument("--log", default=None, help="log file (default: <out>/train.log)")
    t.add_argument("--epochs", type=int, default=10); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup", type=int, default=200, help="linear warm-up steps, then cosine decay to 10%% of lr")
    t.add_argument("--patience", type=int, default=1, help="early stopping after this many epochs without improvement (0 = off)")
    t.add_argument("--rank", type=int, default=256, help="LoRA rank (alpha = 2*rank)")
    t.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout")
    t.add_argument("--select-by", choices=["cer", "loss"], default="cer")
    t.add_argument("--no-lora", action="store_true", help="full fine-tuning")
    t.add_argument("--batch-size", type=int, default=64, help="rows per forward pass")
    t.add_argument("--accum", type=int, default=2, help="forward passes per optimizer step (effective batch = batch-size * accum = 128)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--resume", action="store_true", help="continue from the latest checkpoint-* of --out")
    t.add_argument("--limit", type=int, help="smoke test: only the first N training rows (and N/8 dev rows)")
    q = sub.add_parser("test")
    q.add_argument("--adapter", required=True)
    q.add_argument("--tsv", default=str(paths.GROUND_TRUTH), help="evaluation TSV (abjad<TAB>latin)")
    q.add_argument("--base", default=None, help="base model, e.g. a local copy for offline use")
    q.add_argument("--n", type=int, default=823)
    q.add_argument("--batch", type=int, default=16)
    q.add_argument("--show", type=int, default=0)
    q.add_argument("--purge", default="", help="letters removed from the Arabic source (the paper's purged rows: ه)")
    q.add_argument("--out", default=None, help="write the hypotheses (line<TAB>latin): the file that goes to results/hypotheses")
    q.add_argument("--confusion", default=None, help="write the character confusion matrix to this TSV")
    p = sub.add_parser("predict")
    p.add_argument("--adapter", required=True)
    p.add_argument("--base", default=None)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text"); g.add_argument("--file")
    for x in (q, p):
        x.add_argument("--beams", type=int, default=5)
    for x in (t, q, p):
        x.add_argument("--device", default=None)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "train":
        log_path = a.log or str(Path(a.out) / "train.log")
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(sys.stdout, open(log_path, "a", encoding="utf-8"))
        print(f"logging to {log_path}", flush=True)
        train(a)
    elif a.cmd == "test":
        test(a)
    else:
        predict(a)


if __name__ == "__main__":
    main()
