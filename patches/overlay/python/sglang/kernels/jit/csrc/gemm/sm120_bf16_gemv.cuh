/***************************************************************************************************
 * Native SM120 PTX BF16 GEMV kernel for small-M decode (1 <= M <= 16, lossless BF16).
 *
 * Maps W[N, K] (BF16) as MMA operand A (16 output rows) and X[M, K] (BF16) as MMA operand B
 * (8 tokens per tile) using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with
 * double-buffered `cp.async` 16B loads and PDL-enabled split-K support.
 *
 * Targets Qwen4's latency-critical small-N BF16 projections (in_proj_ba N=64, router gate N=256,
 * QSA indexer N=640, PLE projections, etc.) where cuBLAS falls back to cutlass_80_wmma + splitK
 * at 11-14 us/call.
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace sm120_bf16_gemv {
using namespace device;

__device__ __forceinline__ void mma_m16n8k16_bf16(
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
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Prefetch 16 rows x 64 BF16 elements (128 bytes per row, padded stride 144 bytes) = 2048 B.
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

template <uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(KWarps * 32) void sm120_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ P,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  constexpr uint32_t kMTokens = MTiles * 8u;

  __shared__ __align__(16) uint8_t ws[KWarps][2][16u * 144u];
  __shared__ __align__(16) __nv_bfloat16 xs[KWarps][kMTokens * 64u];
  __shared__ float s_red[KWarps > 1 ? KWarps : 1][16u][kMTokens];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tid = threadIdx.x;
  uint32_t kwarp = tid >> 5;
  uint32_t lane = tid & 31u;

  uint32_t n_base = blockIdx.x * 16u;
  if (n_base >= N) return;

  uint32_t num_kb = K >> 6;  // K / 64
  uint32_t sk_idx = (SplitK > 1) ? blockIdx.y : 0u;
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
    acc0[mt] = 0.f;
    acc1[mt] = 0.f;
    acc2[mt] = 0.f;
    acc3[mt] = 0.f;
  }

  uint32_t first_kb = kb_start + kwarp;
  uint32_t total_steps = (first_kb < kb_end) ? ((kb_end - first_kb + KWarps - 1u) / KWarps) : 0u;

  if (total_steps > 0u) {
    prefetch_bf16_16x64(ws[kwarp][0], W, n_base, first_kb << 6, N, K, lane);
  }
  if (total_steps > 1u) {
    prefetch_bf16_16x64(ws[kwarp][1], W, n_base, (first_kb + KWarps) << 6, N, K, lane);
  }

  for (uint32_t step = 0u; step < total_steps; ++step) {
    uint32_t kb = first_kb + step * KWarps;
    uint32_t k_base = kb << 6;
    uint32_t buf = step & 1u;

    // 32 lanes x 2 BF16 = 64 BF16 per row (1 uint32_t load per lane per token).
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
      prefetch_bf16_16x64(ws[kwarp][buf], W, n_base, (kb + 2u * KWarps) << 6, N, K, lane);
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

  uint32_t gn0 = n_base + r0;
  uint32_t gn1 = n_base + r1;

  if constexpr (SplitK == 1) {
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (tc0 < M) {
        if (gn0 < N) Y[static_cast<size_t>(tc0) * N + gn0] = __float2bfloat16(acc0[mt]);
        if (gn1 < N) Y[static_cast<size_t>(tc0) * N + gn1] = __float2bfloat16(acc2[mt]);
      }
      if (tc1 < M) {
        if (gn0 < N) Y[static_cast<size_t>(tc1) * N + gn0] = __float2bfloat16(acc1[mt]);
        if (gn1 < N) Y[static_cast<size_t>(tc1) * N + gn1] = __float2bfloat16(acc3[mt]);
      }
    }
  } else {
    size_t sk_off = static_cast<size_t>(sk_idx) * M * N;
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (tc0 < M) {
        if (gn0 < N) P[sk_off + static_cast<size_t>(tc0) * N + gn0] = acc0[mt];
        if (gn1 < N) P[sk_off + static_cast<size_t>(tc0) * N + gn1] = acc2[mt];
      }
      if (tc1 < M) {
        if (gn0 < N) P[sk_off + static_cast<size_t>(tc1) * N + gn0] = acc1[mt];
        if (gn1 < N) P[sk_off + static_cast<size_t>(tc1) * N + gn1] = acc3[mt];
      }
    }
  }
}

template <uint32_t SplitK, bool PDL>
__global__ __launch_bounds__(256) void sm120_bf16_sk_reduce_kernel(
    const float* __restrict__ P,
    __nv_bfloat16* __restrict__ Y,
    uint32_t MN) {
  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();
  uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= MN) return;
  float sum = P[idx];
#pragma unroll
  for (uint32_t s = 1u; s < SplitK; ++s) {
    sum += P[static_cast<size_t>(s) * MN + idx];
  }
  Y[idx] = __float2bfloat16(sum);
}

template <uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, bool PDL>
struct Sm120Bf16Gemv {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView p) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t K = static_cast<uint32_t>(x.size(1));
    const uint32_t N = static_cast<uint32_t>(w.size(0));
    if (M == 0 || N == 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    const uint32_t grid_n = (N + 15u) / 16u;
    dim3 grid(grid_n, SplitK);
    LaunchKernel(grid, KWarps * 32u, stream).enable_pdl(PDL)(
        sm120_bf16_gemv_kernel<KWarps, MTiles, SplitK, PDL>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<float*>(p.data_ptr()),
        M,
        N,
        K);

    if constexpr (SplitK > 1) {
      const uint32_t mn = M * N;
      LaunchKernel((mn + 255u) / 256u, 256u, stream).enable_pdl(PDL)(
          sm120_bf16_sk_reduce_kernel<SplitK, PDL>,
          static_cast<const float*>(p.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          mn);
    }
  }
};

}  // namespace sm120_bf16_gemv
}  // namespace sglang
