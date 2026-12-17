"""LLM baseline for Arabic script (aljamiado) -> Latin, served by LM Studio (OpenAI-compatible API).

One line is one call, on the same lines as the rule-based baseline (dev data and speed text).  Two modes:

    zero      zero-shot: the prompt holds the transliteration conventions (letter table of the v2 rule
              table and the reading rules of :mod:`rulebase`), no example and no dev line;
    correct   correction: the same prompt plus the draft of :func:`rulebase.arabic_to_latin`, which the
              model corrects.  An empty or truncated reply falls back to the draft (counted and printed);
    fix       the model sees only the draft, never the Arabic, and a list of the defects such a draft has
              (the confusions the rule-based reader cannot resolve), and returns the repaired Latin line.

    python -m aljamiagen.baselines.lmstudio cer   --mode zero|correct [--limit N] [--lines]
    python -m aljamiagen.baselines.lmstudio speed --mode zero|correct [--limit N] [--lines]

Only the standard library is used.  The server is ``LMSTUDIO_URL`` / ``--base-url`` (default
``http://localhost:1234``), the model ``LMSTUDIO_MODEL`` / ``--model``.  Temperature is 0.
Thinking is switched off per request (``--reasoning off``, LM Studio's native ``/api/v1/chat``); ``--max-tokens``
and ``--timeout`` bound a call.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .. import metrics
from ..dev import DEV_FILE, SPEED_FILE, _summary, read_dev, reference_latin
from ..normalize import clean_latin, latin_form
from ..rules import load_rules
from ..transliterate import latin_to_abjad
from .rulebase import arabic_to_latin, letter_table

DEFAULT_URL = os.environ.get("LMSTUDIO_URL", "http://localhost:1234")
DEFAULT_MODEL = os.environ.get("LMSTUDIO_MODEL", "unsloth/qwen4-35b-a3b")
MODES = ("zero", "correct", "fix")

TASK = ("Transliterate one line of aljamiado into Latin script, following the conventions below. The text is Spanish "
        "of the late Middle Ages and the early modern period (about the 15th to 17th century) written in Arabic script "
        "in a manuscript: the spelling is not modern and must not be modernised (keep forms such as grandia, mesmo, "
        "dīcho, screyentes, y for 'and'). Answer with the Latin line only, in lower case, no comment.")

RULES = """Reading rules (the text is vocalised; read it unit by unit, a unit being a letter with its marks):
- Vowel marks: fatha = a, damma = o (sometimes u), kasra = i.
- A bare seat after a mark lengthens it: fatha + alif = e, kasra + ya = ī, damma + waw = ū, fatha + alif maqsura = á.
  After an emphatic letter (ص ض ط ظ ح خ ع) fatha + alif = ā.
- Shadda: بّ = p, شّ = x, جّ = ch, رّ = rr; other letters are doubled (لّ = ll, نّ = nn).
- A glide after a vowel: kasra + ya + fatha + alif = ie, damma + waw + fatha + alif = ue (ia, io, ua, uo alike).
- ك before e or i is written qu.
- Consonant + ر clusters: كَار + fatha = cre, غَرَ = gra (the helper vowel of the first letter is not read).
- An unmarked final ه is silent; a lone اِ is y; شُ is su and شُشْ is sus.
- Several Latin words may be run together in one Arabic word: you may put spaces where Spanish words begin.
- Latin letters of the target: plain a-z plus ç ḏ ṣ ṭ ẓ ṯ ḍ ḥ ḫ ʿ ñ and the long vowels ā ī ū ō á; no capitals."""

CORRECTION = ("The DRAFT is a mechanical transliteration of the Arabic line and is already about 95% correct. "
              "Return the DRAFT with as few edits as possible. Allowed edits only: o<->u, b<->v, c<->ç, i<->y or "
              "e<->i where the old spelling requires it, adding or removing spaces between words, and restoring a "
              "vowel the script left out. Never translate, never modernise, never invent words, never write "
              "Arabic-style romanisation (no ʾ, š, ṯ unless the draft already has it) and keep every other letter of "
              "the draft unchanged. One line only.")


FIX = """You are given a line of Latin transliteration produced mechanically, letter by letter, from a manuscript of \
aljamiado: Spanish of the late Middle Ages and the early modern period (about the 15th to 17th century) written in \
Arabic script. You do not see the Arabic. Repair the line into the old Spanish it most likely stands for, and keep \
the old spelling (grandia, mesmo, dīcho, screyentes, y for 'and'): never modernise, never translate.

The script cannot tell some sounds apart, so the draft has the same few defects, most frequent first:
1. o and u are written alike: the draft has o where the word needs u, and sometimes u for o (uloryfue = olor y fue).
2. Words are run together: the draft has no spaces between words (lagrandia = la grandia, yes = y es). Add them.
3. c and ç are written alike (ce, ci and ç all give ç or c), so ce/ci/ça may need c or ç; z, s and x likewise.
4. b and v are written alike; y and i are written alike (y alone, or before a vowel, is the word y 'and').
5. An initial r is written like rr: a double rr at the start of a word is r.
6. A vowel (often a final e or a) or a silent initial h may be missing; g and j, and k, q and qu, are mixed up.
Letters with a dot or a bar (ḏ ṣ ṭ ī ū ā ç) mark a distinct Arabic letter: keep them where the word is right, \
and remove them only when the Spanish spelling clearly differs (ḏ is d). Keep every word that is already plausible.
Answer with the repaired line only, in lower case, no comment."""


def system_prompt(mode: str) -> str:
    """The prompt of ``mode``; the letter table is read off the v2 rule table, never typed by hand."""
    if mode == "fix":
        return FIX
    table = "  ".join(f"{arabic}={latin}" for arabic, latin in letter_table().items())
    parts = [TASK, "Consonant letters (Arabic = Latin):\n" + table, RULES]
    if mode == "correct":
        parts.append(CORRECTION)
    return "\n\n".join(parts)


def user_prompt(arabic: str, mode: str, draft: str | None = None) -> str:
    if mode == "fix":
        return draft or ""                          # the Arabic is never sent
    return f"Arabic: {arabic}\nDRAFT: {draft}" if mode == "correct" else arabic


@dataclass
class Reply:
    """What the server said: ``content`` (maybe empty), ``finish`` reason, completion ``tokens``."""
    content: str = ""
    finish: str = ""
    tokens: int = 0


_WARNED: set = set()


def _warn_once(message: str) -> None:
    """Say why a call failed, once per message (the run goes on with an empty reply)."""
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"LM Studio error: {message}", file=sys.stderr, flush=True)


def chat(messages: list, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_URL, max_tokens: int = 1000,
         timeout: float = 600, reasoning: str = "off") -> Reply:
    """The only network call: LM Studio's native ``POST /api/v1/chat``.

    ``reasoning`` is that endpoint's documented per-request switch ("off", "low", "medium", "high", "on"):
    a thinking model such as Qwen4 otherwise spends thousands of tokens (minutes) before answering.
    Any network or HTTP error gives an empty reply (counted by the caller).
    """
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    body = {"model": model, "system_prompt": system, "temperature": 0, "max_output_tokens": max_tokens,
            "input": next(m["content"] for m in reversed(messages) if m["role"] == "user")}
    if reasoning:
        body["reasoning"] = reasoning
    request = urllib.request.Request(base_url.rstrip("/") + "/api/v1/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as handle:
            data = json.load(handle)
        content = "".join(item.get("content", "") for item in data["output"] if item.get("type") == "message")
        tokens = (data.get("stats") or {}).get("total_output_tokens") or 0
        return Reply(content, "length" if tokens >= max_tokens else "stop", tokens)
    except urllib.error.HTTPError as error:   # e.g. a reasoning setting the model does not support
        _warn_once(error.read().decode("utf-8", "replace")[:300])
        return Reply(finish="error")
    except Exception as error:  # timeout, refused connection, bad JSON: an empty reply, never an exception
        _warn_once(repr(error))
        return Reply(finish="error")


def clean_reply(text: str) -> str:
    """The Latin line of a reply: no think block, no code fence, no label; NFKC, lower case, no ``*``."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S)   # also a block cut by max_tokens
    lines = [line.strip().strip("`").strip() for line in text.splitlines()]
    line = next((line for line in lines if line and not line.startswith("```")), "")
    line = re.sub(r"^(latin|answer|transliteration|final)\s*:\s*", "", line, flags=re.I)
    return latin_form(line).lower().replace("*", "").strip()


@dataclass
class Result:
    text: str
    seconds: float
    tokens: int
    finish: str
    empty: bool        # the model gave nothing usable (zero: the line is lost; correct: see fallback)
    fallback: bool     # correct mode only: the rule-based draft was returned instead
    rejected: bool = False   # correct mode only: the model changed more than ``max_edit`` of the draft


def convert(arabic: str, mode: str, max_edit: float | None = None, **client) -> Result:
    """One line, one call.  ``client`` is passed to :func:`chat` (model, base_url, max_tokens, timeout, reasoning).

    ``max_edit`` (correct and fix modes): the correction is a few edits of the draft, so a reply whose edit distance to the
    draft (spaces ignored) exceeds ``max_edit`` of the draft's length is a rewrite and the draft is kept.
    """
    draft = arabic_to_latin(arabic) if mode in ("correct", "fix") else None
    messages = [{"role": "system", "content": system_prompt(mode)},
                {"role": "user", "content": user_prompt(arabic, mode, draft)}]
    start = time.perf_counter()
    reply = chat(messages, **client)
    seconds = time.perf_counter() - start
    text = clean_reply(reply.content)
    empty = not text or reply.finish == "length"
    rejected = bool(draft is not None and not empty and max_edit is not None
                    and metrics.cer(text, draft) > max_edit)
    fallback = draft is not None and (empty or rejected)
    return Result(draft if fallback else text, seconds, reply.tokens, reply.finish, empty, fallback, rejected)


def _counts(results: list) -> str:
    return (f"empty {sum(r.empty for r in results)}  truncated {sum(r.finish == 'length' for r in results)}  "
            f"errors {sum(r.finish == 'error' for r in results)}  rejected {sum(r.rejected for r in results)}  fallback to draft {sum(r.fallback for r in results)}")


def _sample(items: list, limit: int | None) -> list:
    """Every k-th item, so that a limited run still spans the whole file (deterministic)."""
    if not limit or limit >= len(items):
        return items
    return items[::math.ceil(len(items) / limit)][:limit]


def _run(arabics: list, mode: str, **client) -> list:
    """One call per line, with a progress line on stderr (a thinking model needs minutes per line)."""
    results = []
    for i, arabic in enumerate(arabics, 1):
        results.append(convert(arabic, mode, **client))
        print(f"  [{i}/{len(arabics)}] {results[-1].seconds:.0f} s  {results[-1].tokens} tok  {results[-1].finish}",
              file=sys.stderr, flush=True)
    return results


def run_cer(path, mode: str, limit: int | None = None, show: bool = False, **client) -> None:
    pairs = _sample(read_dev(path), limit)
    results = _run([source for source, _ in pairs], mode, **client)
    references = [reference_latin(target) for _, target in pairs]
    print(f"{len(pairs)} lines, mode {mode}, model {client.get('model', DEFAULT_MODEL)}")
    for name, hypotheses in (("lmstudio " + mode, [r.text for r in results]),
                             ("rulebase", [arabic_to_latin(source) for source, _ in pairs])):
        scored = list(zip(hypotheses, references))
        print(f"{name:16s} CER with diacritics {metrics.corpus_cer(scored, True):.3f}   "
              f"without {metrics.corpus_cer(scored, False):.3f}")
    print(_counts(results))
    summary = _summary([r.seconds for r in results], sum(len(source) for source, _ in pairs))
    print(f"time per line: mean {summary['mean_ms'] / 1000:.1f} s  median {summary['median_ms'] / 1000:.1f}  "
          f"p95 {summary['p95_ms'] / 1000:.1f}  max {summary['max_ms'] / 1000:.1f}   "
          f"tokens per line: mean {sum(r.tokens for r in results) / len(results):.0f}")
    if show:
        for i, (result, reference) in enumerate(zip(results, references), 1):
            print(f"  line {i:3d}  {result.seconds:6.1f} s {result.tokens:5d} tok  {result.finish:7s}"
                  f"  hyp {result.text}\n{'':45s}ref {reference}")


def read_hypotheses(path) -> list:
    """Latin hypotheses of a saved run: TSV ``line<TAB>latin`` (header ``line<TAB>latin``), in line order."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [clean_reply(row["latin"]) for row in sorted(rows, key=lambda row: int(row["line"]))]


def run_file(path, show: bool = False) -> None:
    """Score saved hypotheses (a cached run of another system, e.g. an agent) on the dev lines, like ``run_cer``."""
    pairs = read_dev()
    hypotheses = read_hypotheses(path)
    if len(hypotheses) != len(pairs):
        raise SystemExit(f"{path}: {len(hypotheses)} lines, the dev data has {len(pairs)}")
    references = [reference_latin(target) for _, target in pairs]
    print(f"{len(pairs)} lines from {path}")
    for name, texts in (("cached", hypotheses), ("rulebase", [arabic_to_latin(source) for source, _ in pairs])):
        scored = list(zip(texts, references))
        print(f"{name:16s} CER with diacritics {metrics.corpus_cer(scored, True):.3f}   "
              f"without {metrics.corpus_cer(scored, False):.3f}")
    if show:
        for i, (text, reference) in enumerate(zip(hypotheses, references), 1):
            print(f"  line {i:3d}  hyp {text}\n{'':11s}ref {reference}")


def run_speed(path, mode: str, limit: int | None = None, show: bool = False, **client) -> None:
    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle.read().split("\n") if line.strip()]
    texts = _sample([(line, latin_to_abjad(line)) for line in lines], limit)
    results = _run([arabic for _, arabic in texts], mode, **client)
    chars = sum(len(arabic) for _, arabic in texts)
    summary = _summary([r.seconds for r in results], chars)
    print(f"{len(texts)} of {len(lines)} texts, {chars} Arabic chars, mode {mode}, "
          f"model {client.get('model', DEFAULT_MODEL)}")
    print(f"per text: mean {summary['mean_ms'] / 1000:.1f} s  median {summary['median_ms'] / 1000:.1f}  "
          f"p95 {summary['p95_ms'] / 1000:.1f}  max {summary['max_ms'] / 1000:.1f}   {summary['chars_per_s']:.1f} chars/s")
    print(f"tokens per text: mean {sum(r.tokens for r in results) / len(results):.0f}  "
          f"total time {summary['total_ms'] / 1000:.0f} s")
    print(_counts(results))
    known = load_rules().known
    scored = [(r.text, clean_latin(latin, known)) for r, (latin, _) in zip(results, texts)]
    print(f"round trip CER (Latin -> Arabic -> LLM): with diacritics {metrics.corpus_cer(scored, True):.3f}   "
          f"without {metrics.corpus_cer(scored, False):.3f}")
    if show:
        for i, ((latin, arabic), result) in enumerate(zip(texts, results), 1):
            print(f"  text {i:3d} ({len(arabic):3d} chars)  {result.seconds:6.1f} s {result.tokens:5d} tok  {latin[:40]}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aljamiagen.baselines.lmstudio")
    parser.add_argument("command", choices=["cer", "speed"])
    parser.add_argument("path", nargs="?", help="cer: dev TSV; speed: one Latin text per line")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--from-file", help="cer: score saved hypotheses (TSV line<TAB>latin) instead of calling the model")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--reasoning", default="off", choices=["off", "low", "medium", "high", "on"],
                        help="LM Studio per-request setting; a model rejects the values it does not support (Qwen4: off, on)")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-edit", type=float, default=None,
                        help="correct: keep the draft when the reply differs from it by more than this CER")
    parser.add_argument("--limit", type=int, help="run on about N lines, spread evenly over the file")
    parser.add_argument("--lines", action="store_true", help="print every line")
    args = parser.parse_args(argv)
    if args.command == "cer" and args.from_file:
        return run_file(args.from_file, args.lines)
    if not args.mode:
        parser.error("--mode is required (unless cer --from-file)")
    client = {"model": args.model, "base_url": args.base_url, "max_tokens": args.max_tokens, "timeout": args.timeout,
              "reasoning": args.reasoning, "max_edit": args.max_edit}
    if args.command == "speed":
        return run_speed(args.path or SPEED_FILE, args.mode, args.limit, args.lines, **client)
    run_cer(args.path or DEV_FILE, args.mode, args.limit, args.lines, **client)


if __name__ == "__main__":
    main()
