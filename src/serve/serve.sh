#!/usr/bin/env bash
# Host TG-20 (text-only) with vLLM on one A100. vLLM downloads the model from the Hub on first start.
#   pip install vllm
#   bash serve.sh                 # bf16 (exact eval weights)
#   QUANT=fp8 bash serve.sh       # FP8 weight-only on A100: ~1.5x faster decode
# Env: MODEL, PORT, MAX_LEN, GPU_UTIL, MAX_SEQS, QUANT, EXTRA_ARGS.
set -euo pipefail

# shellcheck disable=SC2086
exec vllm serve "${MODEL:-EdonFetaji/translategemma-mk-sq-tg20}" \
  --served-model-name tg-20 \
  --port "${PORT:-8000}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_LEN:-2048}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --max-num-seqs "${MAX_SEQS:-256}" \
  --max-num-batched-tokens 16384 \
  --enable-prefix-caching \
  --generation-config vllm \
  ${QUANT:+--quantization "$QUANT"} \
  ${EXTRA_ARGS:-}
