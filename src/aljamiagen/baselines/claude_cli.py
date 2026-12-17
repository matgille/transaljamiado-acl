"""Zero-shot Claude on aljamiado -> Latin, run through the ``claude`` command line (no API key, no Python dependency).

    python -m aljamiagen.baselines.claude_cli --set data/ground_truth/ood_test.tsv --header --out results/hypotheses/claude_opus_5_5.tsv.tsv [--limit N]

The prompt is that of ``lmstudio.system_prompt("zero")`` (letter table read off the v2 rule table, reading rules) plus a
paragraph that tells the model what the text is and how the edition is written, plus the 39 manuscript dev lines as examples.
The model has no tool (``--tools ""``), no session, no settings; each batch of lines is one call, cached in ``--cache``
so that a rerun reads the answers back instead of calling the model.  The command line has no temperature option: the
runs are made as reproducible as it allows (fixed prompt, fixed batches, fixed effort, answers cached).
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..dev import read_dev
from .lmstudio import system_prompt
from .lora import read_pairs

AWARENESS = """You are working on a corpus of aljamiado: Old Spanish (Castilian, 14th-17th century) written in Arabic script by \
Mudejars and Moriscos, and transcribed into Latin script by editors. What you must know:
- The Arabic is vocalised, but the vowel marks are those of an automatic recogniser or of a scribe: some are missing or wrong. \
Use the Spanish you expect to read to decide, do not follow the marks blindly.
- Word boundaries are unreliable: function words (de, la, el, que, en, y, a...) are often written glued to the next word, and \
a space may fall inside a word. Re-segment into the Spanish words of the edition.
- The edition keeps the old spelling (no modernisation) and writes the letters that Arabic distinguishes: ḏ for ذ, ṭ ḥ ḫ ṣ ẓ ṯ ʿ \
where the Arabic letter is there, ī ō ū for long vowels, ç, x, q for ڧ. Do not use ḏ for every d: only where the source has ذ.
- Passages that are really Arabic (names, quotations, formulas: Allah, Muḥammad, ṣallá Allahu ʿalay-hi, bi-smi...) are written in \
the edition between asterisks in a scholarly transliteration, e.g. *Muḥammad*, *ṣʿm*. Do the same for them.
- The text is in the middle of a manuscript: a line may begin or end inside a word (a hyphen then closes the word, e.g. 'especial-').
- Answer with the Latin line only. Lower case except in the starred Arabic passages (names may be capitalised there)."""

REPLY = ("Transliterate the {n} numbered Arabic lines below. Reply with exactly {n} lines, each 'NUMBER<TAB>latin line', in the same "
         "order, nothing else (no comment, no blank line, no Markdown).\n\n{lines}")


def build_system(dev_pairs: list) -> str:
    shots = "\n".join(f"{arabic}\t{latin}" for arabic, latin in dev_pairs)
    return "\n\n".join([system_prompt("zero"), AWARENESS, "Examples (Arabic<TAB>edition) from manuscript lines of the same corpus:\n" + shots])


def call(system: str, user: str, model: str, effort: str) -> dict:
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--disable-slash-commands",
           "--setting-sources", "", "--no-session-persistence", "--system-prompt", system, "--output-format", "json"]
    done = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=1800)
    if done.returncode:
        raise RuntimeError(done.stderr[-500:] or done.stdout[-500:])
    return json.loads(done.stdout)


def parse(text: str, n: int) -> list:
    got = {}
    for line in text.strip().splitlines():
        head, _, rest = line.partition("\t")
        if head.strip().isdigit() and rest.strip():
            got[int(head)] = rest.strip()
    return [got.get(i + 1, "") for i in range(n)]


def run_batch(k: int, lines: list, system: str, a) -> list:
    user = REPLY.format(n=len(lines), lines="\n".join(f"{i + 1}\t{s}" for i, s in enumerate(lines)))
    key = hashlib.sha1((system + "\0" + user + "\0" + a.model + a.effort).encode()).hexdigest()[:12]
    path = Path(a.cache) / f"batch{k:03d}_{key}.json"
    if path.exists():
        reply = json.loads(path.read_text(encoding="utf-8"))
    else:
        reply = call(system, user, a.model, a.effort)
        path.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    out = parse(reply.get("result", ""), len(lines))
    missing = sum(not x for x in out)
    print(f"batch {k}: {len(lines)} lines, {missing} missing, cost ${reply.get('total_cost_usd', 0):.3f}", file=sys.stderr, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--header", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--model", default="claude-opus-5-5")   # the model of the paper
    p.add_argument("--effort", default="high")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cache", default="results/llm_cache_claude")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    pairs = read_pairs(a.set, a.header)[: a.limit]
    system = build_system(read_dev())
    chunks = [[s for s, _ in pairs[i:i + a.batch]] for i in range(0, len(pairs), a.batch)]
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(lambda kc: run_batch(kc[0], kc[1], system, a), enumerate(chunks)))
    hyps = [h for r in results for h in r]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("line\tlatin\n")
        for n, h in enumerate(hyps, 1):
            f.write(f"{n}\t{h}\n")
    print(f"wrote {len(hyps)} lines to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
