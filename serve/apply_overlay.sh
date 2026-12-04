#!/usr/bin/env bash
set -euo pipefail

# Apply the SM120 Qwen4 patch + kernel overlay to an existing sgl-project/sglang
# checkout pinned to commit b69214f35e86050e9e7663fefb0836c2b630b323 (branch qwen4).
#
# Usage:
#   ./serve/apply_overlay.sh /path/to/sglang-qwen4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="${1:-$REPO_ROOT/sglang-qwen4}"

if [ ! -d "$TARGET_DIR/.git" ]; then
  echo "Error: $TARGET_DIR is not a git checkout of sgl-project/sglang." >&2
  exit 1
fi

echo "Applying patches/sglang-qwen4-sm120.patch to $TARGET_DIR ..."
git -C "$TARGET_DIR" apply --check "$REPO_ROOT/patches/sglang-qwen4-sm120.patch"
git -C "$TARGET_DIR" apply "$REPO_ROOT/patches/sglang-qwen4-sm120.patch"

echo "Copying SM120 kernel overlay and RTX PRO 6000 Triton MoE configs ..."
cp -r "$REPO_ROOT/patches/overlay/." "$TARGET_DIR/"

echo "Done! Overlay applied cleanly to $TARGET_DIR."
