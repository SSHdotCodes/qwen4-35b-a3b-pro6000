/***************************************************************************************************
 * Native SM120 PTX W8A16 FP8 GEMV kernel for small-M decode (1 <= M <= 16).
 *
 * Maps W[N, K] (FP8-E4M3) as MMA operand A (16 output rows) and X[M, K] (BF16->FP16) as
 * MMA operand B (8 tokens), achieving zero M-padding waste at M=8 (DFlash2 verify/draft).
 *
 * Uses Blackwell single-cycle `cvt.rn.f16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
 * with double-buffered `cp.async` 16B coalesced weight loads and intra-CTA K-reduction
 * (single kernel launch, zero workspace allocation, 100% CUDA-graph safe).
 *
 * Supports both:
 *   - Block128 = false: per-channel FP32 scale S[N] (DFlash2 draft layers, lm_head)
 *   - Block128 = true:  block-128x128 FP32 scale S[N/128, K/128] (Qwen4 dense spine)
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {
namespace sm120_w8a16_gemv {
using namespace device;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SGLANG_W8A16_L2_HINTS 1
#else
#define SGLANG_W8A16_L2_HINTS 0
#endif

template <int L2Policy>
__device__ __forceinline__ uint64_t get_l2_policy() {
  unsigned long long p = 0;
#if SGLANG_W8A16_L2_HINTS
  if constexpr (L2Policy == 1) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  } else if constexpr (L2Policy == 2) {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  }
#endif
  return static_cast<uint64_t>(p);
}

template <int L2Policy>
__device__ __forceinline__ void prefetch_w_16x128(
    uint8_t* shared_dst,
    const uint8_t* w_base,
    uint32_t row0,
    uint32_t k_base,
    uint32_t N,
    uint32_t K,
    uint32_t lane,
    uint64_t pol) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = (lane >> 3) + 4u * j;
    uint32_t col = (lane & 7u) * 16u;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst + row * 144u + col));
    uint32_t g_row = row0 + row;
    uint32_t bytes = (g_row < N && (k_base + col) < K) ? 16u : 0u;
    const uint8_t* src = w_base + static_cast<size_t>(bytes ? g_row : 0u) * K + (bytes ? (k_base + col) : 0u);
    if constexpr (SGLANG_W8A16_L2_HINTS && L2Policy != 0) {
      if (bytes == 16u) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "l"(pol) : "memory");
      } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(bytes) : "memory");
      }
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_x_block_warp(
    __half* xs_dst,
    const __nv_bfloat16* x_base,
    uint32_t M,
    uint32_t K,
    uint32_t k_base,
    uint32_t lane) {
  // 32 lanes x 4 elements = 128 elements per row.
  uint32_t col = lane * 4u;
  for (uint32_t m = 0; m < M; ++m) {
    const uint2 raw = *reinterpret_cast<const uint2*>(x_base + static_cast<size_t>(m) * K + k_base + col);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    __half h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __float2half(__bfloat162float(b[i]));
    }
    *reinterpret_cast<uint2*>(xs_dst + m * 128u + col) = *reinterpret_cast<const uint2*>(h);
  }
}

template <bool Block128, uint32_t NWarps, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, int L2Policy = 0>
__global__ __launch_bounds__(NWarps * KWarps * 32) void sm120_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ P,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NWarps == 1 || KWarps == 1, "Either NWarps==1 or KWarps==1");
  constexpr uint32_t kTotalWarps = NWarps * KWarps;
  constexpr uint32_t kMTokens = MTiles * 8u;

  __shared__ __align__(16) uint8_t ws[kTotalWarps][2][16u * 144u];
  __shared__ __align__(16) __half xs[KWarps][kMTokens * 128u];
  __shared__ float s_red[KWarps > 1 ? KWarps : 1][16u][kMTokens];

  PDLTriggerSecondary<SplitK != 1>();
  PDLWaitPrimary<false>();

  uint32_t tid = threadIdx.x;
  uint32_t warp = tid >> 5;
  uint32_t lane = tid & 31u;

  uint32_t nwarp = (NWarps > 1) ? warp : 0u;
  uint32_t kwarp = (KWarps > 1) ? warp : 0u;

  uint32_t n_base = (blockIdx.x * NWarps + nwarp) * 16u;
  if constexpr (NWarps == 1) {
    if (n_base >= N) return;
  }

  uint32_t num_kb = K >> 7;  // K / 128
  uint32_t sk_idx = (SplitK > 1) ? blockIdx.y : 0u;
  uint32_t kb_per_sk = (num_kb + SplitK - 1u) / SplitK;
  uint32_t kb_start = sk_idx * kb_per_sk;
  uint32_t kb_end = kb_start + kb_per_sk;
  if (kb_end > num_kb) kb_end = num_kb;

  uint32_t g = lane >> 2;       // 0..7
  uint32_t t = lane & 3u;       // 0..3
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  uint32_t c0 = 2u * t;
  uint32_t c1 = c0 + 1u;

  float acc0[MTiles], acc1[MTiles], acc2[MTiles], acc3[MTiles];
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    acc0[mt] = 0.f;
    acc1[mt] = 0.f;
    acc2[mt] = 0.f;
    acc3[mt] = 0.f;
  }

  uint32_t first_kb = kb_start + kwarp;
  uint32_t total_steps = (first_kb < kb_end) ? ((kb_end - first_kb + KWarps - 1u) / KWarps) : 0u;

  const uint64_t l2_pol = get_l2_policy<L2Policy>();

  if (total_steps > 0u) {
    prefetch_w_16x128<L2Policy>(ws[warp][0], W, n_base, first_kb << 7, N, K, lane, l2_pol);
  }
  if (total_steps > 1u) {
    prefetch_w_16x128<L2Policy>(ws[warp][1], W, n_base, (first_kb + KWarps) << 7, N, K, lane, l2_pol);
  }

  uint32_t n_blk_offset = Block128 ? ((n_base >> 7) * num_kb) : 0u;

  for (uint32_t step = 0u; step < total_steps; ++step) {
    uint32_t kb = first_kb + step * KWarps;
    uint32_t k_base = kb << 7;
    uint32_t buf = step & 1u;

    // Load X for this 128-element K-block into SMEM while W cp.async is in flight.
    if constexpr (NWarps == 1) {
      load_x_block_warp(xs[kwarp], X, M, K, k_base, lane);
    } else {
      // NWarps > 1, KWarps == 1: all threads cooperate on xs[0]
      uint32_t total_vec = M * 32u;
      for (uint32_t idx = tid; idx < total_vec; idx += kTotalWarps * 32u) {
        uint32_t m = idx >> 5;
        uint32_t col = (idx & 31u) * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + k_base + col);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        __half h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[i] = __float2half(__bfloat162float(b[i]));
        }
        *reinterpret_cast<uint2*>(xs[0] + m * 128u + col) = *reinterpret_cast<const uint2*>(h);
      }
      __syncthreads();
    }

    if (step + 1u < total_steps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wbuf = ws[warp][buf];
    const __half* xbuf = xs[kwarp];

    float bd0[MTiles], bd1[MTiles], bd2[MTiles], bd3[MTiles];
    if constexpr (Block128) {
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        bd0[mt] = 0.f;
        bd1[mt] = 0.f;
        bd2[mt] = 0.f;
        bd3[mt] = 0.f;
      }
    }

#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; ++kk) {
      uint32_t k_off = kk * 16u;
      uint16_t raw0 = *reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 2u * t);
      uint16_t raw1 = *reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 2u * t);
      uint16_t raw2 = *reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 8u + 2u * t);
      uint16_t raw3 = *reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 8u + 2u * t);

      uint32_t a0 = cvt_e4m3x2_to_f16x2(raw0);
      uint32_t a1 = cvt_e4m3x2_to_f16x2(raw1);
      uint32_t a2 = cvt_e4m3x2_to_f16x2(raw2);
      uint32_t a3 = cvt_e4m3x2_to_f16x2(raw3);

#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        uint32_t b_tok = mt * 8u + g;
        uint32_t b0 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 128u + k_off + 2u * t) : 0u;
        uint32_t b1 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 128u + k_off + 8u + 2u * t) : 0u;
        if constexpr (Block128) {
          mma_m16n8k16_f16(bd0[mt], bd1[mt], bd2[mt], bd3[mt], a0, a1, a2, a3, b0, b1);
        } else {
          mma_m16n8k16_f16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
        }
      }
    }

    if constexpr (Block128) {
      float sc = S[n_blk_offset + kb];
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        acc0[mt] += bd0[mt] * sc;
        acc1[mt] += bd1[mt] * sc;
        acc2[mt] += bd2[mt] * sc;
        acc3[mt] += bd3[mt] * sc;
      }
    }

    if constexpr (NWarps > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    if (step + 2u < total_steps) {
      prefetch_w_16x128<L2Policy>(ws[warp][buf], W, n_base, (kb + 2u * KWarps) << 7, N, K, lane, l2_pol);
    }
  }

  // Intra-CTA K-reduction if KWarps > 1.
  if constexpr (KWarps > 1) {
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      s_red[kwarp][r0][tc0] = acc0[mt];
      s_red[kwarp][r0][tc1] = acc1[mt];
      s_red[kwarp][r1][tc0] = acc2[mt];
      s_red[kwarp][r1][tc1] = acc3[mt];
    }
    __syncthreads();
    if (kwarp != 0u) return;

#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      float s0 = s_red[0][r0][tc0];
      float s1 = s_red[0][r0][tc1];
      float s2 = s_red[0][r1][tc0];
      float s3 = s_red[0][r1][tc1];
#pragma unroll
      for (uint32_t kw = 1u; kw < KWarps; ++kw) {
        s0 += s_red[kw][r0][tc0];
        s1 += s_red[kw][r0][tc1];
        s2 += s_red[kw][r1][tc0];
        s3 += s_red[kw][r1][tc1];
      }
      acc0[mt] = s0;
      acc1[mt] = s1;
      acc2[mt] = s2;
      acc3[mt] = s3;
    }
  }

  // Per-channel scaling (when Block128 == false).
  uint32_t gn0 = n_base + r0;
  uint32_t gn1 = n_base + r1;
  if constexpr (!Block128) {
    float sc0 = (gn0 < N) ? S[gn0] : 0.f;
    float sc1 = (gn1 < N) ? S[gn1] : 0.f;
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      acc0[mt] *= sc0;
      acc1[mt] *= sc0;
      acc2[mt] *= sc1;
      acc3[mt] *= sc1;
    }
  }

  if constexpr (SplitK == 1) {
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (gn0 < N) {
        if (tc0 < M) Y[static_cast<size_t>(tc0) * N + gn0] = __float2bfloat16(acc0[mt]);
        if (tc1 < M) Y[static_cast<size_t>(tc1) * N + gn0] = __float2bfloat16(acc1[mt]);
      }
      if (gn1 < N) {
        if (tc0 < M) Y[static_cast<size_t>(tc0) * N + gn1] = __float2bfloat16(acc2[mt]);
        if (tc1 < M) Y[static_cast<size_t>(tc1) * N + gn1] = __float2bfloat16(acc3[mt]);
      }
    }
  } else {
    size_t sk_base = static_cast<size_t>(sk_idx) * M * N;
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (gn0 < N) {
        if (tc0 < M) P[sk_base + static_cast<size_t>(tc0) * N + gn0] = acc0[mt];
        if (tc1 < M) P[sk_base + static_cast<size_t>(tc1) * N + gn0] = acc1[mt];
      }
      if (gn1 < N) {
        if (tc0 < M) P[sk_base + static_cast<size_t>(tc0) * N + gn1] = acc2[mt];
        if (tc1 < M) P[sk_base + static_cast<size_t>(tc1) * N + gn1] = acc3[mt];
      }
    }
  }
}

template <uint32_t SplitK>
__global__ __launch_bounds__(256) void sm120_w8a16_sk_reduce_kernel(
    const float* __restrict__ P,
    __nv_bfloat16* __restrict__ Y,
    uint32_t MN) {
  PDLWaitPrimary<true>();
  uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= MN) return;
  float sum = P[idx];
#pragma unroll
  for (uint32_t s = 1u; s < SplitK; ++s) {
    sum += P[static_cast<size_t>(s) * MN + idx];
  }
  Y[idx] = __float2bfloat16(sum);
}

template <bool Block128, uint32_t NWarps, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, int L2Policy = 0>
struct Sm120W8A16Gemv {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView p) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t K = static_cast<uint32_t>(x.size(1));
    const uint32_t N = static_cast<uint32_t>(w.size(0));
    if (M == 0 || N == 0 || K == 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    const uint32_t grid_x = (N + NWarps * 16u - 1u) / (NWarps * 16u);
    const dim3 grid(grid_x, SplitK, 1);
    const dim3 block(NWarps * KWarps * 32u, 1, 1);

    LaunchKernel(grid, block, stream).enable_pdl(SplitK > 1)(
        sm120_w8a16_gemv_kernel<Block128, NWarps, KWarps, MTiles, SplitK, L2Policy>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const float*>(s.data_ptr()),
        static_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<float*>(p.data_ptr()),
        M,
        N,
        K);

    if constexpr (SplitK > 1) {
      const uint32_t mn = M * N;
      const uint32_t rgrid = (mn + 255u) / 256u;
      LaunchKernel(rgrid, 256u, stream).enable_pdl(true)(
          sm120_w8a16_sk_reduce_kernel<SplitK>,
          static_cast<const float*>(p.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          mn);
    }
  }
};

}  // namespace sm120_w8a16_gemv
}  // namespace sglang
