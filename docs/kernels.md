# SM120 Kernel & Runtime Architecture Notes

All kernels target NVIDIA Blackwell workstation GPUs (`SM120`, e.g. RTX PRO 6000 96 GB GDDR7, RTX 5090) running CUDA 13.5 (`nvcc 13.5.37` with native `createpolicy.fractional.L2::evict_first/last` cache-hint PTX), PyTorch 2.14, Triton 3.8, and FlashInfer 0.7.4 on top of `sgl-project/sglang` (`qwen4` branch, commit `b69214f35e86050e9e7663fefb0836c2b630b323`).

Wave 3 adapts key Blackwell SM120 kernel techniques from [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache-2.0, inspired by `ingine`) into SGLang's full multi-stream serving stack (512K context, 32 concurrent streams, 8-bit FP8 KV cache, vision, tools + reasoning, OpenAI & Anthropic APIs).

## 1. Custom SM120 Kernels

### A. 2-Kernel BF16 NVFP4 MoE Decode + Linear Scales + `L2::evict_first` (`sm120_qw_nvfp4_moe_decode.cuh`)
- **Problem**: On SM120, `ModelOptNvFp4FusedMoE` auto-selected Marlin (`MoeRunnerBackend.MARLIN`), which repacks weights, adds `swizzle_blockscale` overhead, and leaves ~350–450 µs/step on the table at `M <= 8`.
- **Solution** (adapted from `qwengine`'s `moe_decode.cu`):
  - **2 fused kernels (`moe_up_decode_kernel` + `moe_down_decode_kernel`, `DOWN_PAR=4`)** with zero `bucket_routes`, zero `reduce_topk`, and zero shared-memory weight staging.
  - Native BF16 MMA (`cvt.rn.bf16x2.e2m1x2` + `__hmul2` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) with direct linear row-major E4M3 block-16 scales (eliminates `swizzle_blockscale()` VRAM/startup overhead).
  - Non-interleaved `[gate, up]` layout (`UpFirst=false`) matches `ProCreations/Qwen4-35B-A3B-NVFP4-W4A8` directly with zero weight repacking.
  - Streams expert weights with `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B` (`L2::evict_first`), keeping Blackwell's 96 MiB L2 clean for persistent weights & activations, with hardware PDL chaining `moe_up -> moe_down`.
  - Dispatched for `M <= 8` (`SGLANG_QWEN4_QW_MOE_MAX_M=8`), falling back to `sm120_nvfp4_w4a16_moe_swiglu_mma.cuh` (`LinearScales=true`) for `9 <= M <= 64`, and `sm120_w4a8_moe_prefill.cuh` (`LinearScales=true`) for `M > 64`.
- **Measured**: Cuts live W4A8 `verify` from **`5.41–5.55 ms` → `5.06–5.22 ms`** (`−350 to −450 µs/step`, `cos=0.999995`), and boosts prefill from **`31.9K → 33.2K tok/s`**!

### B. L2-Resident NVFP4 Draft Head (`L2::evict_last`) + Fused 2-Kernel 512-Token Supplement (`sm120_w4a16_gemv.cuh`, `sm120_dflash_supp.cuh`)
- **Problem**: With DFlash2 (`block_size=8`), `lm_head` (`[248320, 2048]`) runs twice per step (target verify `M=8` + draft `CandidateSelector` `M=7`). Even in NVFP4 (`286 MB`), the full 248K draft head costs **`189 µs/step`**.
- **Solution** (adapted from `qwengine`'s `dflash.cu`):
  - Quantize the top **65,536** frequency-ranked BPE tokens + 32 Qwen4 special/control tokens (`248044..248075`) into a **72 MiB** NVFP4 draft head pinned in Blackwell's 96 MiB L2 via `L2::evict_last` (`l2_policy=2`), while streaming the 508 MB target `lm_head` and MoE experts with `L2::evict_first` (`l2_policy=1`).
  - Pair with a **fused 2-kernel per-sequence supplement scorer + warp-bitonic top-16 merger** (`dflash_score_supp_{fp8,bf16}_kernel` + `dflash_merge_top16_kernel` in `sm120_dflash_supp.cuh`) that scores up to **512** active rare prompt/output tokens (`id >= 65504`) directly against the full target `lm_head` (FP8 on W4A8, untouched BF16 on Official FP8) in **`9.0–11.6 µs`** (`0.000000` max error vs PyTorch reference).
  - Also quantizes DFlash2's `attention_conv` and `mlp_conv` `kernel_projection` layers to FP8.
- **Measured**: Draft `lm_head` drops from **`317.4 µs` (FP8 248K) → `188.9 µs` (NVFP4 248K) → `33.0 µs` (L2-resident NVFP4 65K) + `10.5 µs` (fused supplement)**, cutting live DFlash2 `draft` time from **`1.06 ms` → `0.94–0.95 ms`** (**−110–120 µs/step**) on both W4A8 and Official FP8!
- **Quality impact**: **Mathematically `0.000000`** on target outputs (speculative verification always accepts/rejects against the untouched target logits). Configurable via `SGLANG_DFLASH_DRAFT_VOCAB` (`65536` default; `0` = full 248K NVFP4 head).

### C. Blackwell 4-CTA Cluster-DSMEM Fused HC Mix (`sm120_qw_hc_mix.cuh`) & Zero-Barrier0 Persistent HC Mix (`hc_mix.py`)
- **Problem**: Qwen4 runs 81 `GatedResidual` HC mix calls per step (`w_down [256, 8192]` + `w_up [8192, 256]` = `8.39 MB` BF16 each = `680 MB/step`).
- **Solution**:
  - For **`M <= 2`**: 4-CTA Blackwell Thread Block Cluster (`__cluster_dims__(4, 1, 1)`) using `mapa.shared::cluster.u32` Distributed Shared Memory (DSMEM) reduction + `barrier.cluster.arrive/wait` (`sm120_qw_hc_mix.cuh`, adapted from `qwengine`'s `gr.cu`): **`3.04 µs` FP8** (vs `6.89 µs` Triton) and **`5.36 µs` BF16** (vs `7.88 µs` Triton), `cos=1.000000`.
  - For **`3 <= M <= 16`** (including `M=8` DFlash2 verify): Zero-barrier0 persistent Triton HC mix (`hc_mix.py`) that zeroes the 16 KB L2-hot `t_raw` buffer in the previous epilogue (`9.26 µs` lossless BF16 on Official FP8; `5.88 µs` microbench / `~7.3 µs` live FP8 on W4A8).
  - `hc_combine_norm.cuh` fuses the 4-stream HC combine + `GemmaRMSNorm` for both models.

### D. Lossless PDL SM120 PTX Small-N BF16 GEMV (`sm120_bf16_gemv.cuh`)
- Replaces slow cuBLAS `cutlass_80_wmma` fallbacks on `in_proj_ba` (`N=64`: **`7.43 → 1.64 µs`**, `4.53×`), MoE router `gate` (`N=256`: `2.20 µs`), and QSA indexer (`N=640`: `2.65 µs`). **100% lossless BF16** (`cos=1.000000`) on both W4A8 and Official FP8.

### E. Tuned PDL SM120 PTX W8A16 FP8 GEMV (`sm120_w8a16_gemv.cuh`, `_vega_fp8_gemv.py`, `fp8.py`)
- Zero-padding `M=8` MMA layout (`cvt.rn.f16x2.e4m3x2` + `m16n8k16.f16`) with `L2::evict_first` for large weights (`N >= 4096`) and tuned `split_k=1` on `K=2048` (saving `sk_reduce_kernel` on `2048×2048` and `2560×2048` draft layers).
- Extended to `N <= 9216` (`14.89 vs 23.84 µs` on QSA `qkv_proj`), keeping `N=12288` (`in_proj_qkvz`) on Triton W8A16 (`16.2 vs 18.97 µs`).
- Also wired into `Fp8LinearMethod.apply()` (`fp8.py`) for **Official FP8's** 20 untouched block-128 FP8 QSA projections (`10× qkv_proj` + `10× o_proj`), reading untouched checkpoint weights with full BF16 activations at decode (`1 <= M <= 16`) while leaving prefill (`M > 16`) unchanged (**`0.000000 KLD` / `100.00%` top-1 agreement**).

### F. SM120 FP8-TC W4A8 MoE Prefill (`sm120_w4a8_moe_prefill.cuh`) & Official FP8 MoE/QSA/GDN Tuning
- `sm120_w4a8_moe_prefill.cuh` (`m16n8k32.e4m3` + `LinearScales=true` + fused Triton `_fused_silu_mul_fp8`) delivers **33.0–33.2K tok/s** prefill (19K–77K) and **32.7K tok/s** at 132.7K tokens (`4.06s` TTFT).
- Official FP8 uses custom RTX PRO 6000 Triton 3.8 FP8 MoE configs (`E=256, N=512, block_shape=[128, 128]`), fused SwiGLU+FP8 quant, QSA Direct-FP8 paged prefill, and FlashInfer CuTe-DSL GDN (**30.6–30.8K tok/s** prefill, **30.3K tok/s** at 132.7K).

---

## 2. RTX PRO 6000 GDDR7 Bandwidth Ceiling Analysis

Measured sustained GDDR7 bandwidth on RTX PRO 6000 Blackwell (`1,792 GB/s` theoretical): **`~1,600 GB/s`** (`508 MB` `lm_head` in `317.4 µs`).

| Component (`block_size=8` step) | W4A8 Bytes / Step | W4A8 BW Floor | Official FP8 Bytes / Step | FP8 BW Floor |
|---|---:|---:|---:|---:|
| Routed MoE (`40L × ~44 unique experts`) | `3.11 GB` | `1.94 ms` | `~5.50 GB` | `3.44 ms` |
| Target dense spine + HC + `lm_head` + small-N | `2.39 GB` | `1.49 ms` | `~3.50 GB` | `2.19 ms` |
| DFlash2 draft (`5L` FP8 + L2-resident 65K NVFP4 head) | `0.25 GB` | `0.16 ms` | `0.25 GB` | `0.16 ms` |
| **Pure weight-read floor (`@ 1,600 GB/s`)** | **`5.75 GB`** | **`3.59 ms`** | **`~9.25 GB`** | **`5.78 ms`** |
| Non-GEMM (GDN, QSA, HC norm, MoE route, draft attn/selector, SGLang runtime) | — | `~1.8–1.9 ms` | — | `~1.9 ms` |
| **Realistic multi-stream hardware floor** | — | **`~5.4–5.5 ms`** | — | **`~7.7 ms`** |
| **Measured live step time (Wave 3)** | — | **`6.03–6.19 ms` (~90%)** | — | **`8.42–8.57 ms` (~91%)** |
