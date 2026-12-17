#!/usr/bin/env bash
# Pilot order: the core "main" experiment for every model first, then the secondary
# experiments for the two-family design (Qwen, Gemma). Resumable: rerun to continue.
# Gemma3n-E4B is excluded: with llama-cpp-python 0.3.38 both Docker GGUF builds return empty or <pad>-only output
# (see docs/decisions.md, item 13). Run it through Ollama in the full study.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
MAIN_MODELS="Qwen2.5-3B Llama3.2-3B Qwen3-4B-2507 Gemma3-4B Qwen3.5-4B Gemma4-E4B"
FAMILY_MODELS="Qwen2.5-3B Qwen3-4B-2507 Qwen3.5-4B Gemma3-4B Gemma4-E4B"
for m in $MAIN_MODELS; do
  $PY scripts/run_experiments.py --exp main --only "$m"
done
for m in $FAMILY_MODELS; do
  $PY scripts/run_experiments.py --only "$m" --exp order_first order_last hist_5 hist_20 prompt_system prompt_concise repeat_t07
done
echo ALL_DONE
