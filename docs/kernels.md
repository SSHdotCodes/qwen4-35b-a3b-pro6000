# SM120 Kernel & Runtime Architecture Notes

All kernels target NVIDIA Blackwell workstation GPUs (`SM120`, e.g. RTX PRO 6000 96 GB GDDR7, RTX 5090) running CUDA 13.0, PyTorch 2.14, Triton 3.8, and FlashInfer 0.7.4 on top of `sgl-project/sglang` (`qwen4` branch, commit `b69214f35e86050e9e7663fefb0836c2b630b323`).

## 1. Custom SM120 Kernels

### A. NVFP4 Draft-Only `lm_head` (`sm120_w4a16_gemv.cuh`)
- **Problem**: With DFlash2 (`block_size=8`), `lm_head` (`[248320, 2048]`) runs twice per step: once for target verification (`M=8`) and once inside DFlash2's `CandidateSelector` (`M=7`). Even in FP8 (`508 MB`), each call takes **317 µs**.
- **Solution**: Quantize a private draft-only copy of `lm_head` to linear-layout block-16 NVFP4 (`286 MB` weights + E4M3 scales) while leaving the target `lm_head` completely untouched. Uses `cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, and `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`NWarps=2, KWarps=1`).
- **Measured**: **`317.4 µs → 188.9 µs`** (`1.68×` faster, **−128.5 µs/step**), `cos=0.9955`, **100% ref-top-1-in-top-16 recall** (re-scored in BF16 by DFlash2's `CandidateSelector`).
- **Quality impact**: **Mathematically 0.000000** on target outputs (speculative verification always accepts/rejects against the untouched target logits). Speeds up both W4A8 and Official FP8.

### B. Lossless PDL SM120 PTX Small-N BF16 GEMV (`sm120_bf16_gemv.cuh`)
- **Problem**: SGLang's `sm12x_bf16_gemv` has `MIN_N = 2048`, so Qwen4's 80 small-N BF16 projections (`30× GDN in_proj_ba [64, 2048]`, `40× MoE router gate [256, 2048]`, `10× QSA indexer [640, 2048]`) fall back to `cutlass_80_wmma` + `cublasLt::splitKreduce`, costing ~0.92 ms/step in live decode.
- **Solution**: Native `m16n8k16.bf16` double-buffered `cp.async` GEMV with Blackwell hardware PDL (`enable_pdl(true)`) overlapping the tiny `sk_reduce` launch (`SplitK=8` for `N=64, 640`, `SplitK=4` for `N=256`).
- **Measured**: `in_proj_ba` (`N=64`): **`7.43 µs → 1.64 µs`** (**4.53×** faster); `router_gate` (`N=256`): **`2.20 µs`**; `index_qk_proj` (`N=640`): **`2.65 µs`**. **100% lossless BF16** (`cos=1.000000`), speeds up both W4A8 and Official FP8.

### C. PDL SM120 PTX W8A16 FP8 GEMV (`sm120_w8a16_gemv.cuh` + `_vega_fp8_gemv.py`)
- **Problem**: Triton's `tl.dot` pads `M=8` to `16` and under-utilizes SMs on `N=2048..4096` decode projections (`GDN out_proj`, `QSA o_proj`, `shared_expert`, DFlash2 draft layers).
- **Solution**: Maps `W[N, K]` (FP8-E4M3) as MMA operand `A` (16 rows) and `X[M, K]` (BF16→FP16) as MMA operand `B` (`8` tokens — zero M-padding waste at `M=8`), using `cvt.rn.f16x2.e4m3x2` + `m16n8k16.f16` with PDL split-K for `N <= 3072, K >= 2048`. Dispatched for `1 <= M <= 16, N <= 8192`; wider shapes (`N >= 9216`, `lm_head`) stay on Triton W8A16 (`85–95%` GDDR7 bandwidth), and `M > 64` uses `fp8_scaled_mm` W8A8 on SM120 FP8 Tensor Cores (`740 TFLOPs`).
- **Measured**: `GDN out_proj` / `QSA o_proj` (`[2048, 4096]`): **`15.8 µs → 6.5 µs`** (**2.4×** faster); `cos=0.999999`.

### D. SM120 FP8-TC W4A8 MoE Prefill (`sm120_w4a8_moe_prefill.cuh` + `sm120_w4a8_moe.py`)
- **Problem**: `W4A8_NVFP4_FP8` checkpoints store block-16 NVFP4 routed expert weights with FP8 activation calibration (`input_scale`). Decode (`M <= 64`) uses Marlin NVFP4 W4A16 (`45.7 µs/layer` at `M=8`, saturating GDDR7 bandwidth), while prefill (`M > 64`) needs high-compute Tensor Core throughput without W4A4 activation degradation.
- **Solution**: Custom SM120 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (`BM=128, BN=128, BK=64`) kernel that dynamically quantizes activations to per-token FP8, dequantizes NVFP4 weights in-register to FP8 (`cos_deq=0.9983`), uses a fused Triton `_fused_silu_mul_fp8` intermediate stage, and accumulates `fc2` via L2-hot FP32 `atomicAdd`.
- **Measured**: Delivers **30.6K–31.9K tok/s** prefill (22K–91K tokens) and **31.3K tok/s** at 132.7K tokens — matching/beating Official FP8's **30.2K–31.0K tok/s** prefill while keeping W4A8 fidelity.

### E. Zero-Barrier0 Persistent Hyper-Connection Mix (`hc_mix.py`) & Fused HC Combine+Norm (`hc_combine_norm.cuh`)
- **Problem**: Qwen4 runs 81 `GatedResidual` HC mix calls per step (`w_down [256, 8192]` + `w_up [8192, 256]` = `8.39 MB` BF16 each = `680 MB/step`), costing `866 µs/step` (`10.7 µs/call`) with 3 global GPU-scope spin barriers.
- **Solution**: Eliminates Barrier #0 by having the last CTA zero the persistent `16 KB` L2-hot `t_raw` buffer alongside resetting the 2-counter barrier in the epilogue.
  - **Lossless BF16 (Official FP8)**: `10.29 µs → 9.26 µs` (`cos=1.000000`, `−83 µs/step`).
  - **Per-channel FP8 W8A16 (W4A8)**: `10.29 µs → 5.88 µs` microbench / `8.2 µs` live (`cos=0.999997`, `−206 µs/step`).
- `hc_combine_norm.cuh` fuses the 4-stream HC combine + `GemmaRMSNorm` for both models.

### F. Official FP8 Lossless MoE + QSA + GDN Tuning
- **SM120 Tuned FP8 MoE Configs**: Custom RTX PRO 6000 Triton 3.8 configs for `E=256, N=512, block_shape=[128, 128]` (`fc1` and `fc2` down-proj) + fused SwiGLU + block-128 FP8 quant (`SGLANG_QWEN4_FUSE_MOE_SILU_FP8=1`).
- **QSA Direct-FP8 Paged Prefill** (`qwen_sparse_attn_backend.py`, `sparse_attn.py`) and **FlashInfer CuTe-DSL GDN** (`gdn_flashinfer.py`) enabled on SM120.

---

## 2. RTX PRO 6000 GDDR7 Bandwidth Ceiling Analysis

Measured sustained GDDR7 bandwidth on RTX PRO 6000 Blackwell (`1,792 GB/s` theoretical): **`~1,600 GB/s`** (`508 MB` `lm_head` in `317.4 µs`).

| Component (`block_size=8` step) | W4A8 Bytes / Step | W4A8 BW Floor | Official FP8 Bytes / Step | FP8 BW Floor |
|---|---:|---:|---:|---:|
| Routed MoE (`40L × ~44 unique experts`) | `3.11 GB` | `1.94 ms` | `~5.50 GB` | `3.44 ms` |
| Target dense spine + HC + `lm_head` + small-N | `2.39 GB` | `1.49 ms` | `~3.50 GB` | `2.19 ms` |
| DFlash2 draft (`5L` FP8 + NVFP4 `lm_head`) | `0.54 GB` | `0.34 ms` | `0.54 GB` | `0.34 ms` |
| **Pure weight-read floor (`@ 1,600 GB/s`)** | **`6.04 GB`** | **`3.78 ms`** | **`~9.54 GB`** | **`5.96 ms`** |
| Unavoidable non-GEMM (GDN, QSA, HC norm, MoE align/route, draft attn/selector, graph transitions) | — | `~1.9–2.0 ms` | — | `~2.0 ms` |
| **Realistic hardware floor** | — | **`~5.7–5.8 ms`** | — | **`~8.0 ms`** |
| **Measured live step time** | — | **`6.56 ms` (~88%)** | — | **`8.72 ms` (~91%)** |
