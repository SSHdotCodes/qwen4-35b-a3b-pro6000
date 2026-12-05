#!/usr/bin/env bash
set -euo pipefail

# Launch Official Qwen/Qwen4-35B-A3B-FP8 (100% untouched target weights) + RadixArk DFlash2
# on one RTX PRO 6000 Blackwell (SM120, 96 GB).
# Wave 3 verified (2026-12-05):
#   0.000000 KLD / 100.00% top-1 agreement vs baseline (PPL 2.6308)
#   bs=1 step: 8.42-8.57 ms (draft 0.94 ms + verify 7.42-7.61 ms)
#   T=1.0 (recommended): 363.4 med / 392.1 mean / 564.5 max (non-think), 289.7 med / 355.9 mean / 603.2 max (think)
#   T=0.0 (greedy):      417.8 med / 440.7 mean / 661.0 max (non-think), 300.8 med / 356.2 mean / 552.4 max (think)
#   Prefill: 30.6-30.8K tok/s (132.7K needle PASS at 30.3K tok/s), 512K session context, 2.11M 8-bit FP8 KV pool, 25 streams.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-sglang}"

export CUDA_HOME="${CUDA_HOME:-$VENV_DIR/lib/python3.12/site-packages/nvidia/cu13}"
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export MAX_JOBS="${MAX_JOBS:-4}"

# Strictly lossless SM120 optimizations (target weights 100% untouched!)
export SGLANG_DFLASH_DRAFT_FP8="${SGLANG_DFLASH_DRAFT_FP8:-1}"
export SGLANG_DFLASH_DRAFT_NVFP4_LAYERS="${SGLANG_DFLASH_DRAFT_NVFP4_LAYERS:-0}"
export SGLANG_DFLASH_DRAFT_NVFP4_HEAD="${SGLANG_DFLASH_DRAFT_NVFP4_HEAD:-1}"
# 65536 = L2-resident 65K NVFP4 draft head (L2::evict_last) + fused 512-token supplement (0.000000 KLD impact).
# Set to 0 for full 248K draft head.
export SGLANG_DFLASH_DRAFT_VOCAB="${SGLANG_DFLASH_DRAFT_VOCAB:-65536}"
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH="${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-0}"
export SGLANG_QWEN4_SM120_W8A16_GEMV="${SGLANG_QWEN4_SM120_W8A16_GEMV:-1}"
export SGLANG_QWEN4_SM120_BF16_GEMV="${SGLANG_QWEN4_SM120_BF16_GEMV:-1}"
export SGLANG_QWEN4_FUSE_MOE_SILU_FP8="${SGLANG_QWEN4_FUSE_MOE_SILU_FP8:-1}"
export SGLANG_QWEN4_SM120_CLUSTER_HC_MIX="${SGLANG_QWEN4_SM120_CLUSTER_HC_MIX:-1}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen4-35B-A3B-FP8}"
DRAFT_PATH="${DRAFT_PATH:-RadixArk/Qwen4-35B-A3B-Dflash2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30066}"
SERVED_MODEL="${SERVED_MODEL:-qwen4-35b-a3b-fp8}"

exec python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --context-length 524288 \
  --kv-cache-dtype fp8_e4m3 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static "${MEM_FRAC:-0.84}" \
  --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE:-128}" \
  --chunked-prefill-size 8192 \
  --weight-loader-drop-cache-after-load \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_PATH" \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-multimodal \
  --enable-cache-report \
  --trust-remote-code \
  "$@"
