/***************************************************************************************************
 * Native SM120 PTX Fused Hyper-Connection Mix (BF16 lossless + FP8 W8A16) for 1 <= M <= 16.
 *
 * Replaces Triton's 3-grid-barrier `_hc_mix_persistent_kernel` (~10.7 us/call x 81 = 866 us/step)
 * with 2 PDL-overlapped SM120 Tensor Core MMA kernels (zero spin-wait barriers, zero atomics,
 * 100% deterministic, zero memset):
 *   1) hc_down:    t_partial[sk, m, r] = x[m, K] @ w_down[R, K]^T       (K=8192, R=256)
 *   2) hc_up_gate: t = silu(sum_sk(t_partial) * inv_hc)
 *                  gate = sigmoid(t @ w_up[HC*HS, R]^T)
 *                  out[m, j] = inv_hc * sum_g(gate[m, g, j] * x[m, g*HS + j])
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {
namespace sm120_hc_mix {
using namespace device;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void prefetch_bf16_16x64(
    uint8_t* shared_dst,
    const __nv_bfloat16* w_base,
    uint32_t row0,
    uint32_t k_base,
    uint32_t N,
    uint32_t K,
    uint32_t lane) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = (lane >> 3) + 4u * j;
    uint32_t col_bytes = (lane & 7u) * 16u;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst + row * 144u + col_bytes));
    uint32_t g_row = row0 + row;
    uint32_t g_col = k_base + (col_bytes >> 1);
    uint32_t bytes = (g_row < N && g_col < K) ? 16u : 0u;
    const void* src =
        reinterpret_cast<const uint8_t*>(w_base + static_cast<size_t>(bytes ? g_row : 0u) * K + (bytes ? g_col : 0u));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void prefetch_fp8_16x128(
    uint8_t* shared_dst,
    const uint8_t* w_base,
    uint32_t row0,
    uint32_t k_base,
    uint32_t N,
    uint32_t K,
    uint32_t lane) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = (lane >> 3) + 4u * j;
    uint32_t col = (lane & 7u) * 16u;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst + row * 144u + col));
    uint32_t g_row = row0 + row;
    uint32_t bytes = (g_row < N && (k_base + col) < K) ? 16u : 0u;
    const uint8_t* src = w_base + static_cast<size_t>(bytes ? g_row : 0u) * K + (bytes ? (k_base + col) : 0u);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// =================================================================================================
// 100% LOSSLESS BF16 KERNELS
// =================================================================================================

template <uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(KWarps * 32) void hc_down_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    float* __restrict__ P,
    uint32_t M,
    uint32_t R,
    uint32_t K) {
  constexpr uint32_t kMTokens = MTiles * 8u;
  __shared__ __align__(16) uint8_t ws[KWarps][2][16u * 144u];
  __shared__ __align__(16) __nv_bfloat16 xs[KWarps][kMTokens * 64u];
  __shared__ float s_red[KWarps][16u][kMTokens];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tid = threadIdx.x;
  uint32_t kwarp = tid >> 5;
  uint32_t lane = tid & 31u;

  uint32_t r_base = blockIdx.x * 16u;
  if (r_base >= R) return;

  uint32_t num_kb = K >> 6;  // K / 64
  uint32_t sk_idx = blockIdx.y;
  uint32_t kb_per_sk = (num_kb + SplitK - 1u) / SplitK;
  uint32_t kb_start = sk_idx * kb_per_sk;
  uint32_t kb_end = kb_start + kb_per_sk;
  if (kb_end > num_kb) kb_end = num_kb;

  uint32_t g = lane >> 2;
  uint32_t t = lane & 3u;
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  uint32_t c0 = 2u * t;
  uint32_t c1 = c0 + 1u;

  float acc0[MTiles], acc1[MTiles], acc2[MTiles], acc3[MTiles];
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    acc0[mt] = acc1[mt] = acc2[mt] = acc3[mt] = 0.f;
  }

  uint32_t first_kb = kb_start + kwarp;
  uint32_t total_steps = (first_kb < kb_end) ? ((kb_end - first_kb + KWarps - 1u) / KWarps) : 0u;

  if (total_steps > 0u) prefetch_bf16_16x64(ws[kwarp][0], W_down, r_base, first_kb << 6, R, K, lane);
  if (total_steps > 1u) prefetch_bf16_16x64(ws[kwarp][1], W_down, r_base, (first_kb + KWarps) << 6, R, K, lane);

  for (uint32_t step = 0u; step < total_steps; ++step) {
    uint32_t kb = first_kb + step * KWarps;
    uint32_t k_base = kb << 6;
    uint32_t buf = step & 1u;

    for (uint32_t m = 0u; m < M; ++m) {
      *reinterpret_cast<uint32_t*>(xs[kwarp] + m * 64u + lane * 2u) =
          *reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(m) * K + k_base + lane * 2u);
    }

    if (step + 1u < total_steps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wbuf = ws[kwarp][buf];
    const __nv_bfloat16* xbuf = xs[kwarp];

#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
      uint32_t k_off_elem = kk * 16u;
      uint32_t k_off_bytes = kk * 32u;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(wbuf + r0 * 144u + k_off_bytes + 4u * t);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(wbuf + r1 * 144u + k_off_bytes + 4u * t);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(wbuf + r0 * 144u + k_off_bytes + 16u + 4u * t);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(wbuf + r1 * 144u + k_off_bytes + 16u + 4u * t);
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        uint32_t b_tok = mt * 8u + g;
        uint32_t b0 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 64u + k_off_elem + 2u * t) : 0u;
        uint32_t b1 =
            (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 64u + k_off_elem + 8u + 2u * t) : 0u;
        mma_m16n8k16_bf16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncwarp();
    if (step + 2u < total_steps) {
      prefetch_bf16_16x64(ws[kwarp][buf], W_down, r_base, (kb + 2u * KWarps) << 6, R, K, lane);
    }
  }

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
      float s0 = s_red[0][r0][tc0], s1 = s_red[0][r0][tc1];
      float s2 = s_red[0][r1][tc0], s3 = s_red[0][r1][tc1];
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

  uint32_t gr0 = r_base + r0;
  uint32_t gr1 = r_base + r1;
  size_t sk_off = static_cast<size_t>(sk_idx) * M * R;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      if (gr0 < R) P[sk_off + static_cast<size_t>(tc0) * R + gr0] = acc0[mt];
      if (gr1 < R) P[sk_off + static_cast<size_t>(tc0) * R + gr1] = acc2[mt];
    }
    if (tc1 < M) {
      if (gr0 < R) P[sk_off + static_cast<size_t>(tc1) * R + gr0] = acc1[mt];
      if (gr1 < R) P[sk_off + static_cast<size_t>(tc1) * R + gr1] = acc3[mt];
    }
  }
}

template <uint32_t HC, uint32_t R, uint32_t MTiles, uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(HC * 32) void hc_up_gate_bf16_kernel(
    const float* __restrict__ P,
    const __nv_bfloat16* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Out,
    uint32_t M,
    uint32_t HS) {
  constexpr uint32_t kMTokens = MTiles * 8u;
  constexpr uint32_t kTotalThreads = HC * 32u;
  constexpr uint32_t kSteps = R / 64u;
  constexpr float inv_hc = 1.0f / static_cast<float>(HC);

  __shared__ __align__(16) uint8_t ws[HC][2][16u * 144u];
  __shared__ __align__(16) __nv_bfloat16 t_smem[kMTokens * R];
  __shared__ float s_branch[HC][16u][kMTokens];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tid = threadIdx.x;
  uint32_t hc_g = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t j_base = blockIdx.x * 16u;
  if (j_base >= HS) return;

  // Prefetch first 2 W_up chunks immediately while reducing P -> t_smem!
  uint32_t w_row0 = hc_g * HS + j_base;
  prefetch_bf16_16x64(ws[hc_g][0], W_up, w_row0, 0u, HC * HS, R, lane);
  if constexpr (kSteps > 1u) {
    prefetch_bf16_16x64(ws[hc_g][1], W_up, w_row0, 64u, HC * HS, R, lane);
  }

  // Cooperatively reduce SplitK partials from L2 -> SiLU -> BF16 in t_smem.
  uint32_t mr = M * R;
  for (uint32_t idx = tid; idx < mr; idx += kTotalThreads) {
    float sum = P[idx];
#pragma unroll
    for (uint32_t s = 1u; s < SplitK; ++s) {
      sum += P[static_cast<size_t>(s) * mr + idx];
    }
    float a = sum * inv_hc;
    float silu = a / (1.0f + expf(-a));
    t_smem[idx] = __float2bfloat16(silu);
  }
  __syncthreads();

  uint32_t g = lane >> 2;
  uint32_t t = lane & 3u;
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  uint32_t c0 = 2u * t;
  uint32_t c1 = c0 + 1u;

  float acc0[MTiles], acc1[MTiles], acc2[MTiles], acc3[MTiles];
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    acc0[mt] = acc1[mt] = acc2[mt] = acc3[mt] = 0.f;
  }

#pragma unroll
  for (uint32_t step = 0u; step < kSteps; ++step) {
    uint32_t r_off = step * 64u;
    uint32_t buf = step & 1u;
    if (step + 1u < kSteps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wbuf = ws[hc_g][buf];
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
      uint32_t k_off_elem = r_off + kk * 16u;
      uint32_t k_off_bytes = kk * 32u;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(wbuf + r0 * 144u + k_off_bytes + 4u * t);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(wbuf + r1 * 144u + k_off_bytes + 4u * t);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(wbuf + r0 * 144u + k_off_bytes + 16u + 4u * t);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(wbuf + r1 * 144u + k_off_bytes + 16u + 4u * t);
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        uint32_t b_tok = mt * 8u + g;
        uint32_t b0 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(t_smem + b_tok * R + k_off_elem + 2u * t) : 0u;
        uint32_t b1 =
            (b_tok < M) ? *reinterpret_cast<const uint32_t*>(t_smem + b_tok * R + k_off_elem + 8u + 2u * t) : 0u;
        mma_m16n8k16_bf16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncwarp();
    if (step + 2u < kSteps) {
      prefetch_bf16_16x64(ws[hc_g][buf], W_up, w_row0, (step + 2u) * 64u, HC * HS, R, lane);
    }
  }

  uint32_t gj0 = j_base + r0;
  uint32_t gj1 = j_base + r1;
  uint32_t K = HC * HS;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      float x0 = __bfloat162float(X[static_cast<size_t>(tc0) * K + hc_g * HS + gj0]);
      float x2 = __bfloat162float(X[static_cast<size_t>(tc0) * K + hc_g * HS + gj1]);
      s_branch[hc_g][r0][tc0] = (1.0f / (1.0f + expf(-acc0[mt]))) * x0;
      s_branch[hc_g][r1][tc0] = (1.0f / (1.0f + expf(-acc2[mt]))) * x2;
    }
    if (tc1 < M) {
      float x1 = __bfloat162float(X[static_cast<size_t>(tc1) * K + hc_g * HS + gj0]);
      float x3 = __bfloat162float(X[static_cast<size_t>(tc1) * K + hc_g * HS + gj1]);
      s_branch[hc_g][r0][tc1] = (1.0f / (1.0f + expf(-acc1[mt]))) * x1;
      s_branch[hc_g][r1][tc1] = (1.0f / (1.0f + expf(-acc3[mt]))) * x3;
    }
  }
  __syncthreads();

  if (hc_g != 0u) return;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      float s0 = s_branch[0][r0][tc0], s2 = s_branch[0][r1][tc0];
#pragma unroll
      for (uint32_t b = 1u; b < HC; ++b) {
        s0 += s_branch[b][r0][tc0];
        s2 += s_branch[b][r1][tc0];
      }
      Out[static_cast<size_t>(tc0) * HS + gj0] = __float2bfloat16(s0 * inv_hc);
      Out[static_cast<size_t>(tc0) * HS + gj1] = __float2bfloat16(s2 * inv_hc);
    }
    if (tc1 < M) {
      float s1 = s_branch[0][r0][tc1], s3 = s_branch[0][r1][tc1];
#pragma unroll
      for (uint32_t b = 1u; b < HC; ++b) {
        s1 += s_branch[b][r0][tc1];
        s3 += s_branch[b][r1][tc1];
      }
      Out[static_cast<size_t>(tc1) * HS + gj0] = __float2bfloat16(s1 * inv_hc);
      Out[static_cast<size_t>(tc1) * HS + gj1] = __float2bfloat16(s3 * inv_hc);
    }
  }
}

// =================================================================================================
// FP8 W8A16 KERNELS (2x LESS WEIGHT BANDWIDTH)
// =================================================================================================

template <uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(KWarps * 32) void hc_down_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_down_fp8,
    const float* __restrict__ S_down,
    float* __restrict__ P,
    uint32_t M,
    uint32_t R,
    uint32_t K) {
  constexpr uint32_t kMTokens = MTiles * 8u;
  __shared__ __align__(16) uint8_t ws[KWarps][2][16u * 144u];
  __shared__ __align__(16) __half xs[KWarps][kMTokens * 128u];
  __shared__ float s_red[KWarps][16u][kMTokens];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tid = threadIdx.x;
  uint32_t kwarp = tid >> 5;
  uint32_t lane = tid & 31u;

  uint32_t r_base = blockIdx.x * 16u;
  if (r_base >= R) return;

  uint32_t num_kb = K >> 7;  // K / 128
  uint32_t sk_idx = blockIdx.y;
  uint32_t kb_per_sk = (num_kb + SplitK - 1u) / SplitK;
  uint32_t kb_start = sk_idx * kb_per_sk;
  uint32_t kb_end = kb_start + kb_per_sk;
  if (kb_end > num_kb) kb_end = num_kb;

  uint32_t g = lane >> 2;
  uint32_t t = lane & 3u;
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  uint32_t c0 = 2u * t;
  uint32_t c1 = c0 + 1u;

  float acc0[MTiles], acc1[MTiles], acc2[MTiles], acc3[MTiles];
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    acc0[mt] = acc1[mt] = acc2[mt] = acc3[mt] = 0.f;
  }

  uint32_t first_kb = kb_start + kwarp;
  uint32_t total_steps = (first_kb < kb_end) ? ((kb_end - first_kb + KWarps - 1u) / KWarps) : 0u;

  if (total_steps > 0u) prefetch_fp8_16x128(ws[kwarp][0], W_down_fp8, r_base, first_kb << 7, R, K, lane);
  if (total_steps > 1u) prefetch_fp8_16x128(ws[kwarp][1], W_down_fp8, r_base, (first_kb + KWarps) << 7, R, K, lane);

  for (uint32_t step = 0u; step < total_steps; ++step) {
    uint32_t kb = first_kb + step * KWarps;
    uint32_t k_base = kb << 7;
    uint32_t buf = step & 1u;

    uint32_t col = lane * 4u;
    for (uint32_t m = 0u; m < M; ++m) {
      const uint2 raw = *reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + k_base + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
      __half h[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) h[i] = __float2half(__bfloat162float(b[i]));
      *reinterpret_cast<uint2*>(xs[kwarp] + m * 128u + col) = *reinterpret_cast<const uint2*>(h);
    }

    if (step + 1u < total_steps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wbuf = ws[kwarp][buf];
    const __half* xbuf = xs[kwarp];

#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; ++kk) {
      uint32_t k_off = kk * 16u;
      uint32_t a0 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 2u * t));
      uint32_t a1 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 2u * t));
      uint32_t a2 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 8u + 2u * t));
      uint32_t a3 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 8u + 2u * t));
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        uint32_t b_tok = mt * 8u + g;
        uint32_t b0 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 128u + k_off + 2u * t) : 0u;
        uint32_t b1 =
            (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 128u + k_off + 8u + 2u * t) : 0u;
        mma_m16n8k16_f16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncwarp();
    if (step + 2u < total_steps) {
      prefetch_fp8_16x128(ws[kwarp][buf], W_down_fp8, r_base, (kb + 2u * KWarps) << 7, R, K, lane);
    }
  }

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
      float s0 = s_red[0][r0][tc0], s1 = s_red[0][r0][tc1];
      float s2 = s_red[0][r1][tc0], s3 = s_red[0][r1][tc1];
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

  uint32_t gr0 = r_base + r0;
  uint32_t gr1 = r_base + r1;
  float sc0 = (gr0 < R) ? S_down[gr0] : 0.f;
  float sc1 = (gr1 < R) ? S_down[gr1] : 0.f;
  size_t sk_off = static_cast<size_t>(sk_idx) * M * R;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      if (gr0 < R) P[sk_off + static_cast<size_t>(tc0) * R + gr0] = acc0[mt] * sc0;
      if (gr1 < R) P[sk_off + static_cast<size_t>(tc0) * R + gr1] = acc2[mt] * sc1;
    }
    if (tc1 < M) {
      if (gr0 < R) P[sk_off + static_cast<size_t>(tc1) * R + gr0] = acc1[mt] * sc0;
      if (gr1 < R) P[sk_off + static_cast<size_t>(tc1) * R + gr1] = acc3[mt] * sc1;
    }
  }
}

template <uint32_t HC, uint32_t R, uint32_t MTiles, uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(HC * 32) void hc_up_gate_fp8_kernel(
    const float* __restrict__ P,
    const uint8_t* __restrict__ W_up_fp8,
    const float* __restrict__ S_up,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Out,
    uint32_t M,
    uint32_t HS) {
  constexpr uint32_t kMTokens = MTiles * 8u;
  constexpr uint32_t kTotalThreads = HC * 32u;
  constexpr uint32_t kSteps = R / 128u;
  constexpr float inv_hc = 1.0f / static_cast<float>(HC);

  __shared__ __align__(16) uint8_t ws[HC][2][16u * 144u];
  __shared__ __align__(16) __half t_smem[kMTokens * R];
  __shared__ float s_branch[HC][16u][kMTokens];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tid = threadIdx.x;
  uint32_t hc_g = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t j_base = blockIdx.x * 16u;
  if (j_base >= HS) return;

  uint32_t w_row0 = hc_g * HS + j_base;
  prefetch_fp8_16x128(ws[hc_g][0], W_up_fp8, w_row0, 0u, HC * HS, R, lane);
  if constexpr (kSteps > 1u) {
    prefetch_fp8_16x128(ws[hc_g][1], W_up_fp8, w_row0, 128u, HC * HS, R, lane);
  }

  uint32_t mr = M * R;
  for (uint32_t idx = tid; idx < mr; idx += kTotalThreads) {
    float sum = P[idx];
#pragma unroll
    for (uint32_t s = 1u; s < SplitK; ++s) {
      sum += P[static_cast<size_t>(s) * mr + idx];
    }
    float a = sum * inv_hc;
    float silu = a / (1.0f + expf(-a));
    t_smem[idx] = __float2half(silu);
  }
  __syncthreads();

  uint32_t g = lane >> 2;
  uint32_t t = lane & 3u;
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  uint32_t c0 = 2u * t;
  uint32_t c1 = c0 + 1u;

  float acc0[MTiles], acc1[MTiles], acc2[MTiles], acc3[MTiles];
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    acc0[mt] = acc1[mt] = acc2[mt] = acc3[mt] = 0.f;
  }

#pragma unroll
  for (uint32_t step = 0u; step < kSteps; ++step) {
    uint32_t r_off = step * 128u;
    uint32_t buf = step & 1u;
    if (step + 1u < kSteps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wbuf = ws[hc_g][buf];
#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; ++kk) {
      uint32_t k_off = kk * 16u;
      uint32_t a0 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 2u * t));
      uint32_t a1 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 2u * t));
      uint32_t a2 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r0 * 144u + k_off + 8u + 2u * t));
      uint32_t a3 = cvt_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(wbuf + r1 * 144u + k_off + 8u + 2u * t));
#pragma unroll
      for (uint32_t mt = 0; mt < MTiles; ++mt) {
        uint32_t b_tok = mt * 8u + g;
        uint32_t b0 =
            (b_tok < M) ? *reinterpret_cast<const uint32_t*>(t_smem + b_tok * R + r_off + k_off + 2u * t) : 0u;
        uint32_t b1 =
            (b_tok < M) ? *reinterpret_cast<const uint32_t*>(t_smem + b_tok * R + r_off + k_off + 8u + 2u * t) : 0u;
        mma_m16n8k16_f16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncwarp();
    if (step + 2u < kSteps) {
      prefetch_fp8_16x128(ws[hc_g][buf], W_up_fp8, w_row0, (step + 2u) * 128u, HC * HS, R, lane);
    }
  }

  uint32_t gj0 = j_base + r0;
  uint32_t gj1 = j_base + r1;
  float sc0 = S_up[hc_g * HS + gj0];
  float sc1 = S_up[hc_g * HS + gj1];
  uint32_t K = HC * HS;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      float x0 = __bfloat162float(X[static_cast<size_t>(tc0) * K + hc_g * HS + gj0]);
      float x2 = __bfloat162float(X[static_cast<size_t>(tc0) * K + hc_g * HS + gj1]);
      s_branch[hc_g][r0][tc0] = (1.0f / (1.0f + expf(-(acc0[mt] * sc0)))) * x0;
      s_branch[hc_g][r1][tc0] = (1.0f / (1.0f + expf(-(acc2[mt] * sc1)))) * x2;
    }
    if (tc1 < M) {
      float x1 = __bfloat162float(X[static_cast<size_t>(tc1) * K + hc_g * HS + gj0]);
      float x3 = __bfloat162float(X[static_cast<size_t>(tc1) * K + hc_g * HS + gj1]);
      s_branch[hc_g][r0][tc1] = (1.0f / (1.0f + expf(-(acc1[mt] * sc0)))) * x1;
      s_branch[hc_g][r1][tc1] = (1.0f / (1.0f + expf(-(acc3[mt] * sc1)))) * x3;
    }
  }
  __syncthreads();

  if (hc_g != 0u) return;
#pragma unroll
  for (uint32_t mt = 0; mt < MTiles; ++mt) {
    uint32_t tc0 = mt * 8u + c0;
    uint32_t tc1 = mt * 8u + c1;
    if (tc0 < M) {
      float s0 = s_branch[0][r0][tc0], s2 = s_branch[0][r1][tc0];
#pragma unroll
      for (uint32_t b = 1u; b < HC; ++b) {
        s0 += s_branch[b][r0][tc0];
        s2 += s_branch[b][r1][tc0];
      }
      Out[static_cast<size_t>(tc0) * HS + gj0] = __float2bfloat16(s0 * inv_hc);
      Out[static_cast<size_t>(tc0) * HS + gj1] = __float2bfloat16(s2 * inv_hc);
    }
    if (tc1 < M) {
      float s1 = s_branch[0][r0][tc1], s3 = s_branch[0][r1][tc1];
#pragma unroll
      for (uint32_t b = 1u; b < HC; ++b) {
        s1 += s_branch[b][r0][tc1];
        s3 += s_branch[b][r1][tc1];
      }
      Out[static_cast<size_t>(tc1) * HS + gj0] = __float2bfloat16(s1 * inv_hc);
      Out[static_cast<size_t>(tc1) * HS + gj1] = __float2bfloat16(s3 * inv_hc);
    }
  }
}

template <uint32_t HC, uint32_t R, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
struct Sm120HcMixBf16 {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      tvm::ffi::TensorView p,
      tvm::ffi::TensorView out) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t K = static_cast<uint32_t>(x.size(1));
    const uint32_t HS = K / HC;
    if (M == 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    LaunchKernel(dim3(R / 16u, SplitK), KWarps * 32u, stream).enable_pdl(PDL)(
        hc_down_bf16_kernel<KWarps, MTiles, SplitK, PDL>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_down.data_ptr()),
        static_cast<float*>(p.data_ptr()),
        M,
        R,
        K);

    LaunchKernel(dim3(HS / 16u), HC * 32u, stream).enable_pdl(PDL)(
        hc_up_gate_bf16_kernel<HC, R, MTiles, SplitK, PDL>,
        static_cast<const float*>(p.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        HS);
  }
};

template <uint32_t HC, uint32_t R, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
struct Sm120HcMixFp8 {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down_fp8,
      const tvm::ffi::TensorView s_down,
      const tvm::ffi::TensorView w_up_fp8,
      const tvm::ffi::TensorView s_up,
      tvm::ffi::TensorView p,
      tvm::ffi::TensorView out) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t K = static_cast<uint32_t>(x.size(1));
    const uint32_t HS = K / HC;
    if (M == 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    LaunchKernel(dim3(R / 16u, SplitK), KWarps * 32u, stream).enable_pdl(PDL)(
        hc_down_fp8_kernel<KWarps, MTiles, SplitK, PDL>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_down_fp8.data_ptr()),
        static_cast<const float*>(s_down.data_ptr()),
        static_cast<float*>(p.data_ptr()),
        M,
        R,
        K);

    LaunchKernel(dim3(HS / 16u), HC * 32u, stream).enable_pdl(PDL)(
        hc_up_gate_fp8_kernel<HC, R, MTiles, SplitK, PDL>,
        static_cast<const float*>(p.data_ptr()),
        static_cast<const uint8_t*>(w_up_fp8.data_ptr()),
        static_cast<const float*>(s_up.data_ptr()),
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        HS);
  }
};

}  // namespace sm120_hc_mix
}  // namespace sglang
