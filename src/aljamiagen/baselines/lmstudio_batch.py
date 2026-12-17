"""Zero-shot local model (LM Studio) on aljamiado -> Latin: the same prompt, batches and parsing as ``claude_cli``.

    python -m aljamiagen.baselines.lmstudio_batch --set corpus_OOD.tsv --header --model lmstudio-community/qwen4-35b-a3b \
        --out results/hypotheses/qwen4_35b_a3b.tsv

One call per batch of lines, temperature 0, thinking off (LM Studio's native chat endpoint, as in :mod:`lmstudio`); every raw
reply is cached in ``--cache`` so that a rerun reads it back.  Standard library only.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from ..dev import read_dev
from .claude_cli import REPLY, build_system, parse
from .lmstudio import DEFAULT_URL, chat
from .lora import read_pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--header", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=DEFAULT_URL)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--reasoning", default="off")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--cache", default="results/llm_cache_qwen")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    pairs = read_pairs(a.set, a.header)[: a.limit]
    system = build_system(read_dev())
    hyps = []
    for k, i in enumerate(range(0, len(pairs), a.batch)):
        lines = [s for s, _ in pairs[i:i + a.batch]]
        user = REPLY.format(n=len(lines), lines="\n".join(f"{j + 1}\t{s}" for j, s in enumerate(lines)))
        key = hashlib.sha1((system + "\0" + user + "\0" + a.model + a.reasoning).encode()).hexdigest()[:12]
        path = Path(a.cache) / f"batch{k:03d}_{key}.json"
        if path.exists():
            content = json.loads(path.read_text(encoding="utf-8"))["content"]
        else:
            reply = chat([{"role": "system", "content": system}, {"role": "user", "content": user}], a.model, a.base_url,
                         a.max_tokens, a.timeout, a.reasoning)
            content = reply.content
            if reply.finish != "error":
                path.write_text(json.dumps({"content": content, "finish": reply.finish, "tokens": reply.tokens}), encoding="utf-8")
        out = parse(content, len(lines))
        print(f"batch {k}: {len(lines)} lines, {sum(not x for x in out)} missing", file=sys.stderr, flush=True)
        hyps += out
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("line\tlatin\n")
        for n, h in enumerate(hyps, 1):
            f.write(f"{n}\t{h}\n")
    print(f"wrote {len(hyps)} lines to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
