# Qwen4-35B-A3B (W4A8 & Official FP8) on one RTX PRO 6000

Optimized SGLang `qwen4` setup and custom SM120 Blackwell PTX/Triton kernels for running **Qwen4-35B-A3B** (text + vision, GDN + QSA + 128-D PLE + Hyper-Connections) with **RadixArk DFlash2** speculative decoding on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, SM120)**.

Two verified configurations are shipped side-by-side:
1. **W4A8 Fast Default (`ProCreations/Qwen4-35B-A3B-NVFP4-W4A8`)**: **587.8 median / 602.4 mean / 782.7 max tok/s** decode (`T=0.0`), **578.5 med / 571.3 mean / 798.3 max tok/s** at `T=1.0`, **30.6–31.9K tok/s** prefill, **2.88M-token** 8-bit FP8 KV pool (**32 concurrent streams**), **512K** session context, **94.37% top-1 agreement** vs Official FP8.
2. **Official FP8 Lossless (`Qwen/Qwen4-35B-A3B-FP8`)**: **100% untouched target weights** (verified **`0.000000 KLD` / `100.00%` top-1 agreement**, `PPL 2.6308`), **384.6 med / 441.4 mean / 663.3 max tok/s** (`T=0.0`), **427.1 med / 460.1 mean tok/s** (`T=1.0`), **29.6–31.0K tok/s** prefill, **2.11M-token** 8-bit FP8 KV pool (**25 concurrent streams**), **512K** session context.

Both configurations strictly use **8-bit FP8 KV cache** (`--kv-cache-dtype fp8_e4m3 --qsa-indexer-dtype fp8_e4m3`, BF16 DFlash2 draft KV — never 4-bit KV), support **2048px and 4K vision**, native **OpenAI `/v1/chat/completions`** and **Anthropic `/v1/messages`**, and Qwen4's `qwen4` reasoning & tool-call parsers.

---

## Verified Benchmarks (2026-12-04)

Measured on one RTX PRO 6000 Blackwell Workstation Edition (96 GB, driver `620.70.06`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, FlashInfer `0.7.4`, `sgl-kernel 0.4.11`), pinned to `sgl-project/sglang` branch `qwen4` commit [`b69214f`](https://github.com/sgl-project/sglang/commit/b69214f35e86050e9e7663fefb0836c2b630b323) with `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`).

| Metric | **W4A8 (`ProCreations/Qwen4-35B-A3B-NVFP4-W4A8`)** | **Official FP8 (`Qwen/Qwen4-35B-A3B-FP8`)** |
|---|---:|---:|
| **Live step time (`bs=1`)** | **6.56 ms** (`draft 1.05` + `verify 5.41`) | **8.72 ms** (`draft 1.05` + `verify 7.58`) |
| **`c=1` Non-Think `T=0.0`** | **587.8 med / 602.4 mean / 782.7 max tok/s** | **384.6 med / 441.4 mean / 663.3 max tok/s** |
| **`c=1` Non-Think `T=1.0`** | **578.5 med / 571.3 mean / 798.3 max tok/s** | **427.1 med / 460.1 mean / 597.7 max tok/s** |
| **`c=1` Think `T=0.0`** | **426.0 med / 514.9 mean / 878.5 max tok/s** | **310.0 med / 359.6 mean / 589.1 max tok/s** |
| **`c=1` Think `T=1.0`** | **334.4 med / 454.7 mean / 826.6 max tok/s** | **279.5 med / 370.4 mean / 663.0 max tok/s** |
| **Concurrent Aggregate (`c=4` / `c=8`)** | **984.0** / **1,672.1 tok/s** | **699.4** / **1,217.6 tok/s** |
| **Prefill (`22.8K / 45.7K / 91.4K` tok)** | **30.6K / 31.9K / 31.4K tok/s** | **29.6K / 31.0K / 30.6K tok/s** |
| **132.7K Needle Recall** | **PASS** (`31.3K tok/s`, 4.25s TTFT) | **PASS** (`30.2K tok/s`, 4.39s TTFT) |
| **Vision (`2048×2048` / `3840×2160` 4K)** | **PASS** (0.82s / 2.40s) | **PASS** (0.83s / 2.45s) |
| **Tools + Reasoning (`qwen4` parsers)** | **PASS** | **PASS** |
| **4-Domain KLD / Top-1 vs Official FP8** | `0.0458` / **94.37%** (`PPL 2.6587` vs `2.6308`) | **`0.000000`** / **100.00%** (`PPL 2.6308`) |
| **8-bit FP8 KV Pool / Max Concurrent** | **2,880,704 tokens** / **32 streams** (`6.43 GB` free) | **2,105,792 tokens** / **25 streams** (`6.63 GB` free) |
| **Session Context / Max Output** | **524,288** / **262,144** (native 1M ceiling) | **524,288** / **262,144** (native 1M ceiling) |

Raw JSON outputs for every row are checked in under [`results/20261204/`](results/20261204/).

> **Quality note for W4A8**: Default `serve_w4a8.sh` wraps all 160 dense spine projections (GDN, QSA, shared experts) in block-128 FP8 + FP8 HC mix + per-channel FP8 `lm_head`, keeping PLE in BF16 (`94.37%` top-1 agreement, `PPL 2.6587` vs Official FP8 `2.6308`; code KLD `0.0134`). If you prefer `PPL 2.6379` (`+0.0071` vs Official FP8) at ~0.25 ms/step slower decode, keep QSA/HC in BF16 (`SGLANG_QWEN4_NVFP4_HC_FP8=0`).

> **Real-world agent throughput**: On code edits, diffs, and JSON tool calls, W4A8 averages **550–800+ tok/s** (`c=1`) and **210–325 tok/s per agent** at `c=4..8`. During high-entropy `T=1.0` thinking chains, DFlash2 acceptance drops to ~2.2–3.0 tok/step (~**330–460 tok/s** on W4A8, ~**280–370 tok/s** on FP8) because the step time (`6.56 ms` / `8.72 ms`) is already at **~88–91% of the RTX PRO 6000 GDDR7 bandwidth ceiling** (see [`docs/kernels.md`](docs/kernels.md)).

---

## What's Inside

- **`patches/sglang-qwen4-sm120.patch` + `patches/overlay/`**: Clean diff (`+1,238 / -23` lines across 15 files) + 16 overlay files on top of `sgl-project/sglang@b69214f`:
  - **NVFP4 Draft-Only `lm_head`** (`sm120_w4a16_gemv.cuh`): Cuts DFlash2 draft `lm_head` from **317 µs → 189 µs** (`1.68×`, 100% top-1-in-16 recall, mathematically **0.000000** impact on target logits; speeds up both W4A8 and FP8).
  - **Lossless PDL SM120 PTX Small-N BF16 GEMV** (`sm120_bf16_gemv.cuh`): Replaces slow cuBLAS `cutlass_80_wmma` fallbacks on `in_proj_ba` (`N=64`: **7.43 → 1.64 µs**, `4.53×`), MoE router `gate` (`N=256`), and QSA indexer (`N=640`). Lossless on both models.
  - **PDL SM120 PTX W8A16 FP8 GEMV** (`sm120_w8a16_gemv.cuh` + `_vega_fp8_gemv.py`): Zero-padding `M=8` MMA layout (`2.4×` faster on GDN `out_proj` / QSA `o_proj`).
  - **SM120 FP8-TC W4A8 MoE Prefill** (`sm120_w4a8_moe_prefill.cuh` + `sm120_w4a8_moe.py`): Custom `m16n8k32.e4m3` prefill kernel paired with Marlin NVFP4 W4A16 decode and `W4A8_NVFP4_FP8` ModelOpt loader support.
  - **Zero-Barrier0 Persistent HC Mix** (`hc_mix.py`) & **Fused HC Combine+GemmaRMSNorm** (`hc_combine_norm.cuh`): Faster lossless BF16 HC mix for Official FP8 and FP8 HC mix (`10.3 → 5.9 µs`) for W4A8.
  - **SM120 Tuned Triton FP8 MoE Configs** + **QSA Direct-FP8 Paged Prefill** + **FlashInfer CuTe-DSL GDN** for RTX PRO 6000.
- **`serve/`**: One-command setup and launch scripts for both W4A8 and Official FP8.
- **`bench/`**: Exact decode/prefill (`bench_qwen4.py`), 4-domain KLD/PPL (`eval_kld_sglang.py`), and vision/tools/132.7K needle (`verify_vision_and_tools.py`) scripts.

See [`docs/kernels.md`](docs/kernels.md) for the full kernel design notes and GDDR7 hardware bandwidth floor math.

---

## Quick Start

### Requirements
- Linux with one **RTX PRO 6000 Blackwell 96 GB** (SM120; kernels also target SM120 GPUs such as RTX 5090 with reduced KV/model sizing)
- NVIDIA driver `>= 590` (measured on `620.70.06`), Python 3.12, `git` (and `uv` recommended)
- ~65 GB free disk per checkpoint (~47 GB for W4A8, ~60 GB for Official FP8, ~0.8 GB for DFlash2)
- ~32 GB free host RAM (for pinned FP8 PLE n-gram table offload)

### 1. Clone and Build
```bash
git clone https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000
cd qwen4-35b-a3b-pro6000
./serve/setup.sh
```
*(Already have `sgl-project/sglang` checked out at `b69214f35e86050e9e7663fefb0836c2b630b323`? Run `./serve/apply_overlay.sh /path/to/sglang-qwen4`.)*

### 2. Serve W4A8 (602 tok/s mean) or Official FP8 (441–460 tok/s mean, 100% untouched)
```bash
# Fast default: ProCreations/Qwen4-35B-A3B-NVFP4-W4A8 + RadixArk/Qwen4-35B-A3B-Dflash2 (:30065)
./serve/serve_w4a8.sh

# Full-fidelity lossless: Official Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2 (:30066)
./serve/serve_fp8.sh
```
*(First launch compiles the SM120 CUDA JIT kernels into SGLang's JIT cache; subsequent warm starts take ~65–75s.)*

### 3. Recommended Sampling & Reasoning Controls
- **Official Qwen4 sampling**: `temperature=1.0`, `top_p=0.95`, `top_k=20`
- **Reasoning effort**: OpenAI `reasoning_effort` supports `none` (maps to template `off`), `low`, `high` (default), and `xhigh`. Do not send a conflicting `enable_thinking=False` together with a non-`none` `reasoning_effort`.
- **Both endpoints** expose OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`.

### 4. Reproduce Benchmarks & Verification
```bash
source .venv-sglang/bin/activate

# Decode (c=1,4,8) + Prefill (22K-91K)
python bench/bench_qwen4.py \
  --base-url http://127.0.0.1:30065 \
  --model qwen4-35b-a3b-w4a8 \
  --mode all --prefill-lens 19456,38912,77824 --concurrencies 1,4,8 --temperature 0.0

# 2048px + 4K vision, tool-calling + reasoning, and 132.7K needle recall
python bench/verify_vision_and_tools.py \
  --base-url http://127.0.0.1:30065 --model qwen4-35b-a3b-w4a8

# 4-domain 1,532-token KLD & PPL comparison (dump FP8 ref first, then compare)
python bench/eval_kld_sglang.py dump --base-url http://127.0.0.1:30066 --out kld_fp8.json
python bench/eval_kld_sglang.py dump --base-url http://127.0.0.1:30065 --out kld_w4a8.json
python bench/eval_kld_sglang.py compare --ref kld_fp8.json --cand kld_w4a8.json
```

---

## Key Environment Toggles

| Variable | Default (`W4A8` / `FP8`) | Effect |
|---|---|---|
| `SGLANG_DFLASH_DRAFT_FP8` | `1` / `1` | Quantizes DFlash2 5 draft layers to FP8 W8A16 (lossless to target output) |
| `SGLANG_DFLASH_DRAFT_NVFP4_HEAD` | `1` / `1` | Uses SM120 PTX NVFP4 for draft-only `lm_head` (`317 → 189 µs`, lossless to target) |
| `SGLANG_DFLASH_DRAFT_NVFP4_LAYERS` | `0` / `0` | Optional NVFP4 for 5 draft layers (`0` recommended to preserve acceptance rate) |
| `SGLANG_QWEN4_SM120_BF16_GEMV` | `1` / `1` | Lossless SM120 PTX PDL BF16 GEMV for small-N (`64..1024`) projections |
| `SGLANG_QWEN4_SM120_W8A16_GEMV` | `1` / `1` | SM120 PTX PDL W8A16 GEMV for `1 <= M <= 16, N <= 8192` |
| `SGLANG_QWEN4_NVFP4_DENSE_FP8` | `1` / `0` | Block-128 FP8 dense spine (GDN, QSA, shared experts) on NVFP4/W4A8 checkpoints |
| `SGLANG_QWEN4_NVFP4_LM_HEAD_FP8` | `1` / `0` | Per-channel FP8 target `lm_head` on NVFP4/W4A8 checkpoints |
| `SGLANG_QWEN4_NVFP4_HC_FP8` | `1` / `0` | Per-channel FP8 zero-barrier0 persistent HC mix on NVFP4/W4A8 (`0` = lossless BF16) |
| `SGLANG_QWEN4_FUSE_MOE_SILU_FP8` | `1` / `1` | Fused SwiGLU + FP8 quantization between MoE `fc1` and `fc2` |
| `SGLANG_QWEN4_PROF` | `0` / `0` | Logs per-step CUDA event timing (`total`, `draft`, `verify`, `post`) every 25 steps |

## License

Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Model weights remain subject to their respective upstream licenses on Hugging Face.
