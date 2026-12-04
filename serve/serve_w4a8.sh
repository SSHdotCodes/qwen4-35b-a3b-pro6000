#!/usr/bin/env bash
set -euo pipefail

# Launch Qwen4-35B-A3B NVFP4 W4A8 + RadixArk DFlash2 on one RTX PRO 6000 Blackwell (SM120, 96 GB).
# Verified: 587.8 med / 602.4 mean / 782.7 max tok/s (T=0.0), 578.5 med / 571.3 mean (T=1.0),
# 30.6-31.9K tok/s prefill, 512K session context, 2.88M 8-bit FP8 KV pool, 32 concurrent streams,
# 2048px & 4K vision, tools + reasoning, 94.37% top-1 agreement vs Official FP8.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-sglang}"

export CUDA_HOME="${CUDA_HOME:-$VENV_DIR/lib/python3.12/site-packages/nvidia/cu13}"
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export MAX_JOBS="${MAX_JOBS:-4}"

# SM120 W4A8 + DFlash2 optimization toggles
export SGLANG_DFLASH_DRAFT_FP8="${SGLANG_DFLASH_DRAFT_FP8:-1}"
export SGLANG_DFLASH_DRAFT_NVFP4_LAYERS="${SGLANG_DFLASH_DRAFT_NVFP4_LAYERS:-0}"
export SGLANG_DFLASH_DRAFT_NVFP4_HEAD="${SGLANG_DFLASH_DRAFT_NVFP4_HEAD:-1}"
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH="${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-0}"
export SGLANG_QWEN4_NVFP4_DENSE_FP8="${SGLANG_QWEN4_NVFP4_DENSE_FP8:-1}"
export SGLANG_QWEN4_NVFP4_DENSE_FP8_BLOCK128="${SGLANG_QWEN4_NVFP4_DENSE_FP8_BLOCK128:-1}"
export SGLANG_QWEN4_NVFP4_LM_HEAD_FP8="${SGLANG_QWEN4_NVFP4_LM_HEAD_FP8:-1}"
export SGLANG_QWEN4_NVFP4_HC_FP8="${SGLANG_QWEN4_NVFP4_HC_FP8:-1}"
export SGLANG_QWEN4_SM120_W8A16_GEMV="${SGLANG_QWEN4_SM120_W8A16_GEMV:-1}"
export SGLANG_QWEN4_SM120_BF16_GEMV="${SGLANG_QWEN4_SM120_BF16_GEMV:-1}"
export SGLANG_QWEN4_FUSE_MOE_SILU_FP8="${SGLANG_QWEN4_FUSE_MOE_SILU_FP8:-1}"

MODEL_PATH="${MODEL_PATH:-ProCreations/Qwen4-35B-A3B-NVFP4-W4A8}"
DRAFT_PATH="${DRAFT_PATH:-RadixArk/Qwen4-35B-A3B-Dflash2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30065}"
SERVED_MODEL="${SERVED_MODEL:-qwen4-35b-a3b-w4a8}"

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
  --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE:-160}" \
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
