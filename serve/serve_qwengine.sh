#!/usr/bin/env bash
# Launch RTX PRO 6000-optimized qwengine (Apache-2.0) for ultra-fast single-stream Qwen4-35B-A3B.
# Strictly 8-bit KV cache (--kv k8v8), FP8-A16 dense spine (--dense fp8), NVFP4 MoE, 512K context,
# VRAM-resident 19.07 GiB PLE table, 81,920-vocab NVFP4 L2-pinned draft head, NVFP4 DFlash2 MLP,
# and hybrid DFlash2 + Prompt-Lookup (--spec auto).
set -euo pipefail

QWENGINE_BIN="${QWENGINE_BIN:-./qwengine-ref/build/apps/qwengine-serve}"
MODEL_DIR="${MODEL_DIR:-/home/user/models/qwen4-35b-a3b-w4a8/46080b0aa249db3ae9d78f2a16626a2e06db943f}"
DFLASH_DIR="${DFLASH_DIR:-/home/user/models/qwen4-35b-a3b-dflash2/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30067}"
CTX="${CTX:-524288}"

export QWENGINE_PLE_VRAM="${QWENGINE_PLE_VRAM:-1}"
export QWENGINE_DFLASH_NVFP4_HEAD="${QWENGINE_DFLASH_NVFP4_HEAD:-1}"
export QWENGINE_DFLASH_DRAFT_VOCAB="${QWENGINE_DFLASH_DRAFT_VOCAB:-81920}"
export QWENGINE_DFLASH_NVFP4_MLP="${QWENGINE_DFLASH_NVFP4_MLP:-1}"
# Lossless Leviathan rejection sampling draft temp scale: 1.0 balanced (think+non-think), 0.85 peak non-think code.
export QWENGINE_DFLASH_DRAFT_TEMP_SCALE="${QWENGINE_DFLASH_DRAFT_TEMP_SCALE:-1.0}"
export QWENGINE_DFLASH_MATCH_TRUNC="${QWENGINE_DFLASH_MATCH_TRUNC:-0}"

exec "$QWENGINE_BIN" \
  --model-dir "$MODEL_DIR" \
  --dflash-dir "$DFLASH_DIR" \
  --model-id qwen4-35b-a3b-qwengine \
  --host "$HOST" \
  --port "$PORT" \
  --ctx "$CTX" \
  --prefill-chunk 4096 \
  --kv k8v8 \
  --dense fp8 \
  --spec auto \
  --default-max-tokens 65536 \
  --cors \
  "$@"
