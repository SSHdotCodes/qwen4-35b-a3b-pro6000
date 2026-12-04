#!/usr/bin/env bash
set -euo pipefail

# Reproducible setup for Qwen4-35B-A3B (W4A8 & Official FP8) on RTX PRO 6000 Blackwell (SM120).
# Clones sgl-project/sglang@b69214f35e86050e9e7663fefb0836c2b630b323, applies the SM120 patch +
# kernels, and builds a Python 3.12 venv with CUDA 13.0 / PyTorch 2.14 / FlashInfer 0.7.4 / Triton 3.8.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SGL_DIR="${SGL_DIR:-$REPO_ROOT/sglang-qwen4}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-sglang}"
SGL_COMMIT="b69214f35e86050e9e7663fefb0836c2b630b323"

if [ ! -d "$SGL_DIR/.git" ]; then
  echo "Cloning sgl-project/sglang (branch qwen4, commit $SGL_COMMIT) ..."
  git clone --depth 1 --branch qwen4 https://github.com/sgl-project/sglang.git "$SGL_DIR"
  ACTUAL="$(git -C "$SGL_DIR" rev-parse HEAD)"
  if [ "$ACTUAL" != "$SGL_COMMIT" ]; then
    echo "Fetching pinned commit $SGL_COMMIT ..."
    git -C "$SGL_DIR" fetch --depth 1 origin "$SGL_COMMIT"
    git -C "$SGL_DIR" checkout "$SGL_COMMIT"
  fi
fi

"$SCRIPT_DIR/apply_overlay.sh" "$SGL_DIR"

if [ ! -d "$VENV_DIR" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV_DIR"
  else
    python3.12 -m venv "$VENV_DIR"
  fi
fi

PIP_CMD=("$VENV_DIR/bin/pip")
if command -v uv >/dev/null 2>&1; then
  PIP_CMD=(uv pip install --python "$VENV_DIR/bin/python")
else
  PIP_CMD=("$VENV_DIR/bin/pip" install)
fi

echo "Installing SGLang (editable) and Blackwell SM120 dependencies ..."
"${PIP_CMD[@]}" --upgrade pip wheel setuptools ninja
"${PIP_CMD[@]}" -e "$SGL_DIR/python"

echo ""
echo "Setup complete!"
echo "  Venv:   $VENV_DIR"
echo "  SGLang: $SGL_DIR"
echo "Next:"
echo "  ./serve/serve_w4a8.sh   # 602 tok/s mean (ProCreations/Qwen4-35B-A3B-NVFP4-W4A8 + DFlash2)"
echo "  ./serve/serve_fp8.sh    # 441-460 tok/s mean (Official Qwen/Qwen4-35B-A3B-FP8 + DFlash2, 100% untouched)"
