"""Train the byte-level RNN seq2seq (``transaljam.rnn.model``) abjad -> Latin.  Every training trick is a switch, so each can be ablated.

    python -m transaljam rnn-train --train data/augmented/train.tsv --dev data/augmented/dev.tsv --out models/rnn-aug \
        --ctc 0.3 --sampling 0.25 --guided 0.1 --ema 0.999

Logs, every epoch, the same lines as the Trainer of ``transaljam.seq2seq`` so that ``python -m transaljam track`` plots the run:
    {'eval_dev_loss': ..., 'eval_dev_cer': ..., 'eval_ms_loss': ..., 'eval_ms_cer': ..., 'epoch': 3}
and {'loss': ..., 'epoch': ...} every ``--log-every`` steps.  The best epoch (dev CER, EMA weights) is kept in best.pt, the
mean of the last ``--average`` epochs in average.pt.
"""
import argparse
import copy
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

import torch

from .. import paths
from ..data import read_tsv
from ..metrics import corpus_cer
from .model import BOS, EOS, MASK, PAD, OFFSET, Seq2Seq, decode_ids, encode_text

def add_rulebase(pairs):
    """(abjad, latin) -> (abjad, latin, rule-based transliteration of the abjad), for the dual-source model.

    The rule-based converter is ``aljamiagen.baselines.rulebase`` (standard library only); an empty draft becomes "-"."""
    from aljamiagen.baselines.rulebase import arabic_to_latin
    return [(s, t, arabic_to_latin(s).strip() or "-") for s, t in pairs]


def collate(rows, device):
    """Rows are (abjad, latin) or (abjad, latin, rule-based transliteration); the 3rd source is returned only then."""
    pad = lambda seqs: torch.tensor([x + [PAD] * (max(map(len, seqs)) - len(x)) for x in seqs], device=device)
    lens = lambda seqs: torch.tensor(list(map(len, seqs)), device=device)
    src = [encode_text(r[0]) for r in rows]
    tgt = [encode_text(unicodedata.normalize("NFC", r[1])) + [EOS] for r in rows]
    out = [pad(src), lens(src), pad(tgt), lens(tgt)]
    if len(rows[0]) > 2:
        rb = [encode_text(r[2]) for r in rows]
        out += [pad(rb), lens(rb)]
    return tuple(out)


def batches(pairs, size, rng, shuffle=True):
    """Length-bucketed batches: lines sorted by source length inside random chunks of 50 batches."""
    order = list(range(len(pairs)))
    if shuffle:
        rng.shuffle(order)
    out = []
    for k in range(0, len(order), size * 50):
        chunk = sorted(order[k:k + size * 50], key=lambda i: len(pairs[i][0]))
        out += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    if shuffle:
        rng.shuffle(out)
    return out


@torch.no_grad()
def evaluate(model, pairs, device, beam=1, size=64):
    model.eval()
    hyps, loss, count = [], 0.0, 0
    for idx in batches(pairs, size, None, shuffle=False):
        rows = [pairs[i] for i in idx]
        src, sl, tgt, tl, *rb = collate(rows, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, parts = model.loss(src, sl, tgt, tl, *rb, smoothing=0.0)
            ids = model.decode(src, sl, *rb, beam=beam, max_len=int(tl.max()) + 40)
        loss += parts["ce"] * len(rows)
        count += len(rows)
        hyps += list(zip(idx, [decode_ids(x) for x in ids]))
    hyps = [h for _, h in sorted(hyps)]
    return loss / max(1, count), corpus_cer(list(zip(hyps, [r[1] for r in pairs]))), hyps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True, help="synthetic dev: selects the epoch")
    ap.add_argument("--ms-dev", default=str(paths.DEV_MANUSCRIPT), help="the 39 manuscript lines, reported only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="first N training lines (smoke tests)")
    ap.add_argument("--log-every", type=int, default=50)
    # tricks, each one a switch
    ap.add_argument("--smoothing", type=float, default=0.0, help="label smoothing (0.1 recommended)")
    ap.add_argument("--input-dropout", type=float, default=0.0, help="decoder input bytes replaced by MASK")
    ap.add_argument("--ctc", type=float, default=0.0, help="weight of the CTC loss on the encoder (0.3 recommended)")
    ap.add_argument("--sampling", type=float, default=0.0, help="final scheduled-sampling rate (0.25 recommended)")
    ap.add_argument("--guided", type=float, default=0.0, help="weight of the guided-attention loss (0.1 recommended)")
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--zoneout", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay, evaluated with the EMA weights (0.999 recommended)")
    ap.add_argument("--average", type=int, default=0, help="also average the last N epochs (average.pt)")
    ap.add_argument("--dual", action="store_true", help="second source: the rule-based transliteration of the abjad, read by "
                    "the same encoder (weights shared); memories concatenated, final states summed")
    ap.add_argument("--beam", type=int, default=1, help="beam of the per-epoch evaluation (the final test is ``python -m transaljam rnn-test``)")
    a = ap.parse_args(argv)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, dev = read_tsv(a.train), read_tsv(a.dev)
    ms = read_tsv(a.ms_dev) if Path(a.ms_dev).exists() else []
    if a.limit:
        train = train[: a.limit]
    if a.dual:
        train, dev, ms = (add_rulebase(x) for x in (train, dev, ms))
    print(f"train {len(train)} dev {len(dev)} manuscript {len(ms)} lines on {device}", flush=True)

    model = Seq2Seq(dropout=a.dropout, zoneout=a.zoneout, dual=a.dual).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_epoch = (len(train) + a.batch - 1) // a.batch
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ema = copy.deepcopy(model) if a.ema else None
    history, best, step, start = [], 9.0, 0, time.time()

    for epoch in range(1, a.epochs + 1):
        model.train()
        # scheduled sampling: pure teacher forcing during epoch 1, then a linear ramp to the final rate
        rate = 0.0 if epoch == 1 else a.sampling * (epoch - 1) / max(1, a.epochs - 1)
        running = []
        for idx in batches(train, a.batch, rng):
            step += 1
            src, sl, tgt, tl, *rb = collate([train[i] for i in idx], device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, parts = model.loss(src, sl, tgt, tl, *rb, smoothing=a.smoothing, sampling=rate,
                                         input_dropout=a.input_dropout, ctc=a.ctc, guided=a.guided)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        d = min(a.ema, (1 + step) / (10 + step))      # EMA warm-up: follows the model closely at the start
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            running.append(loss.item())
            if step % a.log_every == 0:
                print({"loss": f"{sum(running) / len(running):.4f}", "learning_rate": f"{sched.get_last_lr()[0]:.2e}",
                       "epoch": f"{epoch - 1 + len(running) / steps_per_epoch:.4f}"}, flush=True)
                running = []
        net = ema if ema is not None else model
        dev_loss, dev_cer, _ = evaluate(net, dev, device, a.beam)
        entry = {"eval_dev_loss": f"{dev_loss:.4f}", "eval_dev_cer": f"{dev_cer:.4f}"}
        if ms:
            ms_loss, ms_cer, _ = evaluate(net, ms, device, a.beam)
            entry.update({"eval_ms_loss": f"{ms_loss:.4f}", "eval_ms_cer": f"{ms_cer:.4f}"})
        entry.update({"sampling": f"{rate:.3f}", "epoch": f"{epoch}", "elapsed_min": f"{(time.time() - start) / 60:.1f}"})
        print(entry, flush=True)
        state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history.append(state)
        torch.save(state, out / f"epoch{epoch}.pt")
        if dev_cer < best:
            best = dev_cer
            torch.save(state, out / "best.pt")
        if a.average and len(history) >= a.average:
            last = history[-a.average:]
            torch.save({k: sum(h[k].float() for h in last) / len(last) for k in last[0]}, out / "average.pt")
        history = history[-max(1, a.average):]
    print(f"best dev CER {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
