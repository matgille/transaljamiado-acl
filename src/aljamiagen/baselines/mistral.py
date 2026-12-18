"""Zero-shot Mistral on aljamiado -> Latin: same prompt, batches and parsing as ``claude_cli``, temperature 0.

    MISTRAL_API_KEY=... python -m aljamiagen.baselines.mistral --set data/ground_truth/ood_test.tsv --header --model mistral-large-2512 \
        --out results/hypotheses/mistral_large_3.tsv

The key is read from the environment only (never written anywhere).  Every raw reply is cached in ``--cache`` (a rerun reads
it back); ``temperature`` is 0 and ``random_seed`` fixed, so a new call is as repeatable as the service allows.  Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..dev import read_dev
from .claude_cli import REPLY, build_system, parse
from .lora import read_pairs

URL = "https://api.mistral.ai/v1/chat/completions"


def call(system: str, user: str, model: str, max_tokens: int, effort: str = "", retries: int = 5) -> dict:
    # reasoning models (mistral-5-*, magistral-*) refuse a fixed temperature: it is set by reasoning_effort.
    # effort "" -> temperature 0 (classic models); "none" -> neither is sent (the model's own default, no thinking asked);
    # "low" | "high" | "max" -> reasoning_effort
    extra = {"temperature": 0} if not effort else {} if effort == "none" else {"reasoning_effort": effort}
    limit = {"max_tokens": max_tokens} if max_tokens > 0 else {}      # --max-tokens 0: no limit is sent
    body = json.dumps({**extra, **limit, "model": model, "random_seed": 0,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    request = urllib.request.Request(URL, body, {"Authorization": "Bearer " + os.environ["MISTRAL_API_KEY"],
                                                 "Content-Type": "application/json", "Accept": "application/json"})
    for attempt in range(retries):
        try:
            return json.load(urllib.request.urlopen(request, timeout=600))
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {error.code}: {error.read()[:300]!r}")
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(5 * 2 ** attempt)


def run_batch(k: int, lines: list, system: str, a) -> list:
    user = REPLY.format(n=len(lines), lines="\n".join(f"{i + 1}\t{s}" for i, s in enumerate(lines)))
    key = hashlib.sha1((system + "\0" + user + "\0" + a.model + a.effort).encode()).hexdigest()[:12]
    path = Path(a.cache) / f"batch{k:03d}_{key}.json"
    if path.exists():
        reply = json.loads(path.read_text(encoding="utf-8"))
    else:
        reply = call(system, user, a.model, a.max_tokens, a.effort)
        path.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    content = reply["choices"][0]["message"]["content"]
    if isinstance(content, list):                  # thinking models: chunks of type "thinking" then "text"
        content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
    out = parse(content, len(lines))
    usage = reply.get("usage", {})
    print(f"batch {k}: {len(lines)} lines, {sum(not x for x in out)} missing, {usage.get('prompt_tokens', 0)}+"
          f"{usage.get('completion_tokens', 0)} tokens", file=sys.stderr, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--header", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--model", default="mistral-large-2512")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=16000, help="thinking models need room for the reasoning; 0 sends no limit")
    p.add_argument("--effort", default="", choices=["", "none", "low", "high", "max"],
                   help="reasoning models (mistral-5-*, mistral-medium-*, mistral-small-*, magistral-*): reasoning_effort; "
                        "'none' sends no setting; default '' = temperature 0 for classic models")
    p.add_argument("--reasoning", action="store_true", help="same as --effort high (kept for the earlier command lines)")
    p.add_argument("--cache", default="results/llm_cache_mistral")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.effort = a.effort or ("high" if a.reasoning else "")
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
