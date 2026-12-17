#!/usr/bin/env bash
# Rule-based baseline and prompted baselines. No GPU. The three LLM runs replay the shipped caches (results/llm_cache_*), so no
# model is called; delete a cache folder, or give another --cache, to query the model again (Claude CLI, Mistral API key in
# MISTRAL_API_KEY, LM Studio on localhost:1234 for Qwen).
source "$(dirname "$0")/common.sh"

# The rule-based baseline needs no run: `python -m transaljam score` computes it from aljamiagen.baselines.rulebase.arabic_to_latin.

$PY -m aljamiagen.baselines.claude_cli --set $OOD --header --model claude-opus-5-5 --effort high \
    --cache results/llm_cache_claude --out $HYPS/claude_opus_5_5.tsv
$PY -m aljamiagen.baselines.mistral --set $OOD --header --model mistral-large-2512 \
    --cache results/llm_cache_mistral --out $HYPS/mistral_large_3.tsv
$PY -m aljamiagen.baselines.lmstudio_batch --set $OOD --header --model lmstudio-community/qwen4-35b-a3b \
    --cache results/llm_cache_qwen --out $HYPS/qwen4_35b_a3b.tsv
