# Qwen4-35B-A3B on one RTX PRO 6000 (96 GB Blackwell SM120)

Optimized single-stream (`qwengine` PRO 6000 Turbo) and multi-stream/vision (`SGLang` Wave 4A) setups with custom SM120 Blackwell PTX/Triton/CUDA kernels for running **Qwen4-35B-A3B** (GDN + QSA + 128-D PLE + Hyper-Connections) with **RadixArk DFlash2** speculative decoding on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, 188 SMs, SM120)**.

Three verified configurations are shipped side-by-side — **all strictly using 8-bit FP8 KV cache (`k8v8` / `fp8_e4m3`, BF16 DFlash2 draft KV — NEVER 4-bit KV) and full 512K context**:

1. **Ultra-Fast Single-Stream + Native Vision (`qwengine` PRO 6000 Turbo on `ProCreations/Qwen4-35B-A3B-NVFP4-W4A8`)**:
   - Built on [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache-2.0) + our RTX PRO 6000 96 GB / 188-SM patch (`patches/qwengine-pro6000-turbo.patch`): **19.07 GiB VRAM-resident PLE table** (GPU-side n-gram hash/gather, zero host page faults), **81,920-vocab NVFP4 L2-pinned draft head** (`90.3 MiB < 96 MiB` L2, matching full 248K acceptance), **NVFP4 DFlash2 5-layer MLP** (100% lossless to target), **`router + shared_gate_up` `aux_stream` overlap**, **16-warp parallel candidate selector**, and a **native CUDA Qwen4-VL ViT vision encoder** (851.8 MiB BF16, cuBLASLt + tiled `m16n8k16` FlashAttention, PIL-compatible bicubic preprocessor via `stb_image` + optional `libwebp`, 3D interleaved mRoPE with zero-overhead decode `rope_delta`, and content-hash-safe multimodal KV prefix caching).
   - **`4.165 ms/step`** (`T=8` verify + DFlash2 = `240.1 steps/s`, `2.894 ms` `T=1` decode), **5.8s cold start**, **49.1 GiB VRAM at 512K ctx (`k8v8`)**!
   - **Official `T=1.0` (`top_p=0.95`, `top_k=20`)**: **650.4 med / 730.0 mean / 1,109.0 max tok/s** Non-Think (**687.1 med / 760.6 mean / 1,133.5 max** with lossless draft temp scale `0.85`), **586.8 med / 690.3 mean / 1,099.0 max tok/s** Think, **1,014.8 tok/s** real-world code editing (`--spec auto` Prompt-Lookup + DFlash2), **894.3 tok/s** `coding-turn1 --sample`, **912.6 tok/s** `coding-turn1` greedy!
   - **Native Vision (`2048px` in `0.66s`, `4K 3840×2160` in `1.87s`, real 2000×1141 UI screenshot OCR in `0.40s` / `0.05s` cached multi-turn follow-up)**, parallel tool calling PASS, reasoning tiers (`none`/`low`/`high`/`xhigh`) PASS, **191.5K needle recall PASS** (`16.7K tok/s`).
2. **Multi-Stream + Vision W4A8 (`SGLang` Wave 4A on `ProCreations/Qwen4-35B-A3B-NVFP4-W4A8`)**:
   - **`5.97–6.14 ms/step`** (`bs=1`, `draft 0.92 + verify 5.03–5.20 ms`) with single-kernel intra-CTA K-split FP8/BF16 GEMV (zero `sk_reduce`), 2-kernel BF16 NVFP4 MoE decode, L2-resident 65K NVFP4 draft head + 512-token supplement, and 4-CTA Cluster-DSMEM HC mix.
   - **502.6 med / 537.1 mean tok/s** (`T=1.0` non-think), peak **895.4 tok/s** (`T=1.0` think), **1,454.4 tok/s** at `c=8`, **33.2K tok/s** prefill, **2048px & 4K vision**, **2.88M-token KV pool (32 concurrent streams)**, OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`, `0.0488` KLD.
3. **Official FP8 Lossless (`SGLang` on `Qwen/Qwen4-35B-A3B-FP8`)**:
   - **100% untouched target weights** (**`0.000000 KLD` / `100.00%` top-1**, `PPL 2.6308`), **`8.42–8.57 ms/step`**, **363.4 med / 392.1 mean / 564.5 max tok/s** (`T=1.0` non-think), **30.8K tok/s** prefill, 4K vision, **25 concurrent streams**, OpenAI + Anthropic APIs.

---

## Verified Benchmarks (2026-12-05)

Measured on one RTX PRO 6000 Blackwell Workstation Edition (96 GB, driver `620.70.06`, CUDA `13.5` nvcc, `RadixArk/Qwen4-35B-A3B-Dflash2` `block_size=8`, strictly 8-bit FP8 KV cache, 512K context).

### Official Recommended Sampling (`T=1.0`, `top_p=0.95`, `top_k=20`) & Production Metrics

| Metric | **`qwengine` PRO 6000 Turbo** (Single-Stream) | **`SGLang` Wave 4A W4A8** (Multi-Stream + Vision) | **`SGLang` Official FP8** (Untouched Lossless) |
|---|---:|---:|---:|
| **Live step time (`bs=1`, `T=8`)** | **`4.165 ms`** (`240.1 steps/s`) | **`5.97–6.14 ms`** (`0.92 + 5.05`) | **`8.42–8.57 ms`** (`0.94 + 7.48`) |
| **`c=1` Non-Think `T=1.0` (4 prompts)** | **635.1 med / 706.5 mean / 956.0 max** *(**687.1 / 760.6 / 1,133.5** at `τ=0.85`)* | **502.6 med / 537.1 mean** | **363.4 med / 392.1 mean / 564.5 max** |
| **`c=1` Think `T=1.0` (4 prompts)** | **586.8 med / 690.3 mean / 1,099.0 max** | **402.1 med / 491.7 mean / 895.4 max** | **289.7 med / 355.9 mean / 603.2 max** |
| **Real Code-Editing `T=1.0` (Non-Think / Think)** | **1,014.8 / 584.8 tok/s** (`--spec auto`) | — | — |
| **`coding-turn1` (`T=1.0` / `T=0.0`)** | **894.3 / 912.6 tok/s** | — | — |
| **`c=1` Non-Think `T=0.0` (4 prompts)** | **722.8 med / 761.0 mean / 1,084.0 max** | **603.3 med / 591.5 mean** *(full-vocab)* | **417.8 med / 440.7 mean / 661.0 max** |
| **`c=1` Think `T=0.0` (4 prompts)** | **631.2 med / 700.4 mean / 1,033.2 max** | **433.6 med / 546.7 mean / 963.8 max** | **300.8 med / 356.2 mean / 552.4 max** |
| **Concurrent Aggregate `T=1.0` (`c=4` / `c=8`)** | Single-stream (`c=1`) | **1,006.6** / **1,454.4 tok/s** | **671.3** / **1,055.6 tok/s** |
| **Prefill Throughput** | **17.0–17.6K tok/s** (`16.7K` @ 191.5K) | **33.0–33.2K tok/s** | **30.6–30.8K tok/s** |
| **Long-Context Needle Recall** | **PASS @ 191.5K tok** (`11.4s TTFT`) | **PASS @ 132.7K tok** (`4.06s TTFT`) | **PASS @ 132.7K tok** (`4.38s TTFT`) |
| **Vision (`2048px` / `4K`)** | **PASS** (`0.66s` / `1.87s`) | **PASS** (`0.79s` / `2.37s`) | **PASS** (`0.86s` / `2.47s`) |
| **Tools + Reasoning (`none/low/high/xhigh`)** | **PASS** | **PASS** | **PASS** |
| **Quality (KLD vs Official FP8)** | ~`0.034` *(FP8-A16 dense)* | `0.0488` / `93.46%` top-1 | **`0.000000`** / **`100.00%`** top-1 |
| **Cold Start / VRAM at 512K ctx (`k8v8`)** | **5.8s** / **49.1 GiB** *(19.1 GiB VRAM PLE + 0.83 GiB ViT)* | ~65s / ~81 GiB (32 streams) | ~65s / ~82 GiB (25 streams) |

Raw JSON outputs are checked in under [`results/20261205/`](results/20261205/) (with earlier Wave 2 baseline results preserved under [`results/20261204/`](results/20261204/)).

> **Building `qwengine` PRO 6000 Turbo**: Clone [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine), apply `git apply patches/qwengine-pro6000-turbo.patch`, build with `cmake --preset release && ninja -C build` (CUDA 13.5 nvcc + GCC 15, ~21s build), and run `./serve/serve_qwengine.sh`. Set `QWENGINE_DFLASH_DRAFT_TEMP_SCALE=0.85` for maximum lossless non-think code throughput (`760.6 mean / 1,133.5 max tok/s` at `T=1.0`).

> **Choosing `SGLANG_DFLASH_DRAFT_VOCAB`**: Default `65536` pins the 72 MiB NVFP4 draft head in Blackwell's 96 MiB L2 via `L2::evict_last` (`33 µs`) and scores up to 512 active rare prompt/output tokens via a fused 2-kernel supplement (`10.5 µs`), cutting `bs=1` step time by `~110–120 µs` on both models (mathematically **`0.000000`** impact on target outputs). Set `SGLANG_DFLASH_DRAFT_VOCAB=0` to use the full 248K NVFP4 draft head (`6.13–6.27 ms/step` W4A8, `603.3 med` `T=0.0`, `1,082 tok/s` at `c=4`) if you run heavy unseen-vocabulary CJK/multilingual or high-concurrency workloads.

> **Quality note for W4A8**: Default `serve_w4a8.sh` uses our 2-kernel BF16 NVFP4 MoE decode (`cos=0.999995`), FP8-TC W4A8 MoE prefill (`33.2K tok/s`), block-128 FP8 dense spine, FP8 HC mix, and per-channel FP8 `lm_head`, keeping PLE in BF16 (`code KLD 0.0141`, overall `0.0488`, `PPL 2.6663` vs Official FP8 `2.6308`). For `0.000000 KLD` / 100% untouched weights, use `serve_fp8.sh`.

---

## What's Inside

- **`patches/sglang-qwen4-sm120.patch` + `patches/overlay/`**: Clean diff (`+1,640 / -28` lines across 16 files) + 22 overlay files on top of `sgl-project/sglang@b69214f`:
  - **2-Kernel BF16 NVFP4 MoE Decode + `L2::evict_first` + Linear Scales** (`sm120_qw_nvfp4_moe_decode.cuh`, `sm120_w4a8_moe.py`): Adapted from `qwengine`'s `moe_decode.cu`; cuts live W4A8 `verify` from **`5.41–5.55 ms` → `5.06–5.22 ms`** (`−350 to −450 µs/step`) with zero weight repacking or scale swizzling.
  - **L2-Resident 65K NVFP4 Draft Head (`L2::evict_last`) + Fused 2-Kernel 512-Token Supplement** (`sm120_w4a16_gemv.cuh`, `sm120_dflash_supp.cuh`): Adapted from `qwengine`'s `dflash.cu`; cuts draft `lm_head` from **`317 µs` → `189 µs` (248K) → `33 µs + 10.5 µs` (65K+supp)**, dropping live DFlash2 `draft` from **`1.06 ms` → `0.94–0.95 ms`** (mathematically `0.000000` impact on target outputs; speeds up both W4A8 and FP8).
  - **4-CTA Cluster-DSMEM Fused HC Mix** (`sm120_qw_hc_mix.cuh`, adapted from `qwengine`'s `gr.cu`) + **Zero-Barrier0 Persistent HC Mix** (`hc_mix.py`) + **Fused HC Combine+GemmaRMSNorm** (`hc_combine_norm.cuh`).
  - **Lossless PDL SM120 PTX Small-N BF16 GEMV** (`sm120_bf16_gemv.cuh`): `in_proj_ba` (`N=64`: **7.43 → 1.64 µs**, `4.53×`), MoE router `gate` (`N=256`), and QSA indexer (`N=640`). Lossless on both models.
  - **Tuned PDL SM120 PTX W8A16 FP8 GEMV** (`sm120_w8a16_gemv.cuh`, `_vega_fp8_gemv.py`, `fp8.py`): Zero-padding `M=8` MMA layout with `L2::evict_first` for W4A8 dense spine AND Official FP8's 20 untouched block-128 QSA projections (`10× qkv_proj` + `10× o_proj`, `0.000000 KLD`).
  - **SM120 FP8-TC W4A8 MoE Prefill** (`sm120_w4a8_moe_prefill.cuh` with `LinearScales=true`): **33.2K tok/s** prefill.
  - **SM120 Tuned Triton FP8 MoE Configs** + **QSA Direct-FP8 Paged Prefill** + **FlashInfer CuTe-DSL GDN** for RTX PRO 6000.
- **`serve/`**: One-command setup and launch scripts for both W4A8 and Official FP8.
- **`bench/`**: Exact decode/prefill (`bench_qwen4.py`), 4-domain KLD/PPL (`eval_kld_sglang.py`), and vision/tools/132.7K needle (`verify_vision_and_tools.py`) scripts.

See [`docs/kernels.md`](docs/kernels.md) for the full kernel design notes and GDDR7 hardware bandwidth floor math.

---

## Quick Start

### Requirements
- Linux with one **RTX PRO 6000 Blackwell 96 GB** (SM120; kernels also target SM120 GPUs such as RTX 5090 with reduced KV/model sizing)
- NVIDIA driver `>= 590` (measured on `620.70.06`), CUDA `>= 13.4` nvcc (for `L2::evict_first/last` cache-hint PTX; automatically handled when using `nvidia-cuda-nvcc` 13.5 in the venv), Python 3.12, `git` (`uv` recommended)
- ~65 GB free disk per checkpoint (~47 GB for W4A8, ~60 GB for Official FP8, ~0.8 GB for DFlash2)
- ~32 GB free host RAM (for pinned FP8 PLE n-gram table offload)

### 1. Clone and Build
```bash
git clone https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000
cd qwen4-35b-a3b-pro6000
./serve/setup.sh
```
*(Already have `sgl-project/sglang` checked out at `b69214f35e86050e9e7663fefb0836c2b630b323`? Run `./serve/apply_overlay.sh /path/to/sglang-qwen4`.)*

### 2. Serve W4A8 (`6.03–6.19 ms/step`) or Official FP8 (`8.42–8.57 ms/step`, 100% untouched)
```bash
# Fast default: ProCreations/Qwen4-35B-A3B-NVFP4-W4A8 + RadixArk/Qwen4-35B-A3B-Dflash2 (:30065)
./serve/serve_w4a8.sh

# Full-fidelity lossless: Official Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2 (:30066)
./serve/serve_fp8.sh
```
*(First launch compiles the SM120 CUDA JIT kernels into SGLang's JIT cache; subsequent warm starts take ~65–80s.)*

### 3. Recommended Sampling & Reasoning Controls
- **Official Qwen4 sampling**: `temperature=1.0`, `top_p=0.95`, `top_k=20`
- **Reasoning effort**: OpenAI `reasoning_effort` supports `none` (maps to template `off`), `low`, `high` (default), and `xhigh`. Do not send a conflicting `enable_thinking=False` together with a non-`none` `reasoning_effort`.
- **Both endpoints** expose OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`.

### 4. Reproduce Benchmarks & Verification
```bash
source .venv-sglang/bin/activate

# Decode (c=1,4,8) at official recommended sampling (T=1.0) + Prefill (4K-64K target / 19K-77K actual)
python bench/bench_qwen4.py \
  --base-url http://127.0.0.1:30065 \
  --model qwen4-35b-a3b-w4a8 \
  --mode all --prefill-lens 4096,16384,32768,65536 --concurrencies 1,4,8 --temperature 1.0

# 2048px + 4K vision, tool-calling + reasoning, and 132.7K needle recall
python bench/verify_vision_and_tools.py \
  --base-url http://127.0.0.1:30065 --model qwen4-35b-a3b-w4a8 --out verify_w4a8.json

# 4-domain 1,528-token KLD & PPL comparison (dump FP8 ref first, then compare)
python bench/eval_kld_sglang.py dump --base-url http://127.0.0.1:30066 --out kld_fp8.json
python bench/eval_kld_sglang.py dump --base-url http://127.0.0.1:30065 --out kld_w4a8.json
python bench/eval_kld_sglang.py compare --ref kld_fp8.json --cand kld_w4a8.json
```

---

## Key Environment Toggles

| Variable | Default (`W4A8` / `FP8`) | Effect |
|---|---|---|
| `SGLANG_QWEN4_SM120_NVFP4_MOE` | `1` / `—` | Enables native SM120 2-kernel BF16 NVFP4 MoE decode + linear-scale FP8-TC prefill |
| `SGLANG_QWEN4_QW_MOE_MAX_M` | `8` / `—` | Max token count using the 2-kernel `qwengine`-style NVFP4 MoE decode (`8` covers DFlash2 `bs=1`) |
| `SGLANG_DFLASH_DRAFT_VOCAB` | `65536` / `65536` | L2-resident NVFP4 draft head size (`L2::evict_last`) + fused 512-token supplement (`0` = full 248K) |
| `SGLANG_DFLASH_DRAFT_FP8` | `1` / `1` | Quantizes DFlash2 5 draft layers + dynamic conv projections to FP8 W8A16 (lossless to target) |
| `SGLANG_DFLASH_DRAFT_NVFP4_HEAD` | `1` / `1` | Uses SM120 PTX NVFP4 for draft-only `lm_head` (lossless to target) |
| `SGLANG_DFLASH_DRAFT_NVFP4_LAYERS` | `0` / `0` | Optional NVFP4 for 5 draft layers (`0` recommended to preserve acceptance rate) |
| `SGLANG_QWEN4_SM120_CLUSTER_HC_MIX` | `1` / `1` | 4-CTA Blackwell Cluster-DSMEM fused HC mix for `M <= 2` |
| `SGLANG_QWEN4_SM120_BF16_GEMV` | `1` / `1` | Lossless SM120 PTX PDL BF16 GEMV for small-N (`64..1024`) projections |
| `SGLANG_QWEN4_SM120_W8A16_GEMV` | `1` / `1` | SM120 PTX PDL W8A16 GEMV for W4A8 dense spine & Official FP8 untouched QSA projections (`N <= 9216`) |
| `SGLANG_QWEN4_NVFP4_DENSE_FP8` | `1` / `0` | Block-128 FP8 dense spine (GDN, QSA, shared experts) on NVFP4/W4A8 checkpoints |
| `SGLANG_QWEN4_NVFP4_LM_HEAD_FP8` | `1` / `0` | Per-channel FP8 target `lm_head` on NVFP4/W4A8 checkpoints |
| `SGLANG_QWEN4_NVFP4_HC_FP8` | `1` / `0` | Per-channel FP8 HC mix on NVFP4/W4A8 (`0` = lossless BF16) |
| `SGLANG_QWEN4_FUSE_MOE_SILU_FP8` | `1` / `1` | Fused SwiGLU + FP8 quantization between MoE `fc1` and `fc2` |
| `SGLANG_QWEN4_PROF` | `0` / `0` | Logs per-step CUDA event timing (`total`, `draft`, `verify`, `post`) every 25 steps |

## License & Attribution

Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Wave 3 SM120 Blackwell kernel techniques adapt ideas from [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache-2.0) and `ingine`. Model weights remain subject to their respective upstream licenses on Hugging Face.
