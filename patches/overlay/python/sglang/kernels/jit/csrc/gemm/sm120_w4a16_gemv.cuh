/***************************************************************************************************
 * Native SM120 PTX NVFP4 W4A16 GEMV kernel for small-M decode (1 <= M <= 16).
 *
 * Designed for DFlash2 draft model layers + draft-only lm_head (100% lossless target output!):
 *   - 2x less memory traffic than FP8 W8A16 (0.5625 B/param vs 1.0 B/param)
 *   - Linear row-major block-16 E4M3 scales S[N, K/16] + per-row FP32 scale2 S2[N]
 *   - Blackwell `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `m16n8k16.f16`
 *   - Double-buffered `cp.async` 16B coalesced weight loads (16x256 FP4 = 2048 B/step)
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {
namespace sm120_w4a16_gemv {
using namespace device;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return out;
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint32_t byte_in_u32) {
  uint32_t out;
  asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
      : "=r"(out)
      : "r"(byte_in_u32));
  return out;
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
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
#define SGLANG_W4A16_L2_HINTS 1
#else
#define SGLANG_W4A16_L2_HINTS 0
#endif

template <int L2Policy>
__device__ __forceinline__ uint64_t get_l2_policy() {
  unsigned long long p = 0;
#if SGLANG_W4A16_L2_HINTS
  if constexpr (L2Policy == 1) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  } else if constexpr (L2Policy == 2) {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  }
#endif
  return static_cast<uint64_t>(p);
}

// Prefetch 16 rows x 256 FP4 weights (128 bytes/row, padded stride 144 bytes) = 2048 B.
template <int L2Policy>
__device__ __forceinline__ void prefetch_fp4_16x256(
    uint8_t* shared_dst,
    const uint8_t* w_base,
    uint32_t row0,
    uint32_t k_byte_base,
    uint32_t N,
    uint32_t K_bytes,
    uint32_t lane,
    uint64_t pol) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = (lane >> 3) + 4u * j;
    uint32_t col = (lane & 7u) * 16u;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst + row * 144u + col));
    uint32_t g_row = row0 + row;
    uint32_t bytes = (g_row < N && (k_byte_base + col) < K_bytes) ? 16u : 0u;
    const uint8_t* src =
        w_base + static_cast<size_t>(bytes ? g_row : 0u) * K_bytes + (bytes ? (k_byte_base + col) : 0u);
    if constexpr (SGLANG_W4A16_L2_HINTS && L2Policy != 0) {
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

template <uint32_t NWarps, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, int L2Policy = 0>
__global__ __launch_bounds__(NWarps * KWarps * 32) void sm120_w4a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ S_e4m3,
    const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ P,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NWarps == 1 || KWarps == 1, "Either NWarps==1 or KWarps==1");
  constexpr uint32_t kTotalWarps = NWarps * KWarps;
  constexpr uint32_t kMTokens = MTiles * 8u;

  __shared__ __align__(16) uint8_t ws[kTotalWarps][2][16u * 144u];
  __shared__ __align__(16) __half xs[KWarps][kMTokens * 256u];
  __shared__ float s_red[KWarps > 1 ? KWarps : 1][16u][kMTokens];

  uint32_t tid = threadIdx.x;
  uint32_t warp = tid >> 5;
  uint32_t lane = tid & 31u;

  uint32_t nwarp = (NWarps > 1) ? warp : 0u;
  uint32_t kwarp = (KWarps > 1) ? warp : 0u;

  uint32_t n_base = (blockIdx.x * NWarps + nwarp) * 16u;
  if constexpr (NWarps == 1) {
    if (n_base >= N) return;
  }

  uint32_t num_kb = K >> 8;  // K / 256
  uint32_t K_bytes = K >> 1;
  uint32_t K_groups = K >> 4;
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
    acc0[mt] = acc1[mt] = acc2[mt] = acc3[mt] = 0.f;
  }

  uint32_t first_kb = kb_start + kwarp;
  uint32_t total_steps = (first_kb < kb_end) ? ((kb_end - first_kb + KWarps - 1u) / KWarps) : 0u;

  const uint64_t l2_pol = get_l2_policy<L2Policy>();

  if (total_steps > 0u) {
    prefetch_fp4_16x256<L2Policy>(ws[warp][0], W_fp4, n_base, first_kb << 7, N, K_bytes, lane, l2_pol);
  }
  if (total_steps > 1u) {
    prefetch_fp4_16x256<L2Policy>(ws[warp][1], W_fp4, n_base, (first_kb + KWarps) << 7, N, K_bytes, lane, l2_pol);
  }

  uint32_t gn0 = n_base + r0;
  uint32_t gn1 = n_base + r1;

  for (uint32_t step = 0u; step < total_steps; ++step) {
    uint32_t kb = first_kb + step * KWarps;
    uint32_t k_base = kb << 8;
    uint32_t grp0 = kb << 4;
    uint32_t buf = step & 1u;

    // Load 256-elem X slice (BF16->FP16) into SMEM while W cp.async is in flight.
    if constexpr (NWarps == 1) {
      uint32_t col = lane * 8u;
      for (uint32_t m = 0u; m < M; ++m) {
        const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base + col);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        __half h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = __float2half(__bfloat162float(b[i]));
        *reinterpret_cast<uint4*>(xs[kwarp] + m * 256u + col) = *reinterpret_cast<const uint4*>(h);
      }
    } else {
      uint32_t total_vec = M * 32u;
      for (uint32_t idx = tid; idx < total_vec; idx += kTotalWarps * 32u) {
        uint32_t m = idx >> 5;
        uint32_t col = (idx & 31u) * 8u;
        const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base + col);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        __half h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = __float2half(__bfloat162float(b[i]));
        *reinterpret_cast<uint4*>(xs[0] + m * 256u + col) = *reinterpret_cast<const uint4*>(h);
      }
      __syncthreads();
    }

    // Hoist 16 E4M3 block-16 scales for r0 and r1 in ONE 16B coalesced uint4 load!
    uint4 sf0_v = (gn0 < N)
                      ? *reinterpret_cast<const uint4*>(S_e4m3 + static_cast<size_t>(gn0) * K_groups + grp0)
                      : make_uint4(0u, 0u, 0u, 0u);
    uint4 sf1_v = (gn1 < N)
                      ? *reinterpret_cast<const uint4*>(S_e4m3 + static_cast<size_t>(gn1) * K_groups + grp0)
                      : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sf0_w[4] = {sf0_v.x, sf0_v.y, sf0_v.z, sf0_v.w};
    uint32_t sf1_w[4] = {sf1_v.x, sf1_v.y, sf1_v.z, sf1_v.w};

    if (step + 1u < total_steps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    const uint8_t* wrow0 = ws[warp][buf] + r0 * 144u;
    const uint8_t* wrow1 = ws[warp][buf] + r1 * 144u;
    const __half* xbuf = xs[kwarp];

#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
      uint32_t w0 = sf0_w[q];
      uint32_t w1 = sf1_w[q];
#pragma unroll
      for (uint32_t sub = 0u; sub < 4u; ++sub) {
        uint32_t g16 = q * 4u + sub;
        uint32_t shift = sub * 8u;
        uint16_t sf_pair = static_cast<uint16_t>(((w0 >> shift) & 0xffu) | (((w1 >> shift) & 0xffu) << 8));
        uint32_t sf_f16x2 = cvt_e4m3x2_to_f16x2(sf_pair);
        uint32_t s0_x2 = __byte_perm(sf_f16x2, sf_f16x2, 0x1010);
        uint32_t s1_x2 = __byte_perm(sf_f16x2, sf_f16x2, 0x3232);

        uint32_t b_off = g16 * 8u;
        uint32_t a0 = mul_f16x2(cvt_e2m1x2_to_f16x2(wrow0[b_off + t]), s0_x2);
        uint32_t a1 = mul_f16x2(cvt_e2m1x2_to_f16x2(wrow1[b_off + t]), s1_x2);
        uint32_t a2 = mul_f16x2(cvt_e2m1x2_to_f16x2(wrow0[b_off + 4u + t]), s0_x2);
        uint32_t a3 = mul_f16x2(cvt_e2m1x2_to_f16x2(wrow1[b_off + 4u + t]), s1_x2);

        uint32_t k_off = g16 * 16u;
#pragma unroll
        for (uint32_t mt = 0; mt < MTiles; ++mt) {
          uint32_t b_tok = mt * 8u + g;
          uint32_t b0 = (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 256u + k_off + 2u * t) : 0u;
          uint32_t b1 =
              (b_tok < M) ? *reinterpret_cast<const uint32_t*>(xbuf + b_tok * 256u + k_off + 8u + 2u * t) : 0u;
          mma_m16n8k16_f16(acc0[mt], acc1[mt], acc2[mt], acc3[mt], a0, a1, a2, a3, b0, b1);
        }
      }
    }

    if constexpr (NWarps > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    if (step + 2u < total_steps) {
      prefetch_fp4_16x256<L2Policy>(ws[warp][buf], W_fp4, n_base, (kb + 2u * KWarps) << 7, N, K_bytes, lane, l2_pol);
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

  float sc0 = (gn0 < N) ? S2[gn0] : 0.f;
  float sc1 = (gn1 < N) ? S2[gn1] : 0.f;

  if constexpr (SplitK == 1) {
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (tc0 < M) {
        if (gn0 < N) Y[static_cast<size_t>(tc0) * N + gn0] = __float2bfloat16(acc0[mt] * sc0);
        if (gn1 < N) Y[static_cast<size_t>(tc0) * N + gn1] = __float2bfloat16(acc2[mt] * sc1);
      }
      if (tc1 < M) {
        if (gn0 < N) Y[static_cast<size_t>(tc1) * N + gn0] = __float2bfloat16(acc1[mt] * sc0);
        if (gn1 < N) Y[static_cast<size_t>(tc1) * N + gn1] = __float2bfloat16(acc3[mt] * sc1);
      }
    }
  } else {
    size_t sk_off = static_cast<size_t>(sk_idx) * M * N;
#pragma unroll
    for (uint32_t mt = 0; mt < MTiles; ++mt) {
      uint32_t tc0 = mt * 8u + c0;
      uint32_t tc1 = mt * 8u + c1;
      if (tc0 < M) {
        if (gn0 < N) P[sk_off + static_cast<size_t>(tc0) * N + gn0] = acc0[mt] * sc0;
        if (gn1 < N) P[sk_off + static_cast<size_t>(tc0) * N + gn1] = acc2[mt] * sc1;
      }
      if (tc1 < M) {
        if (gn0 < N) P[sk_off + static_cast<size_t>(tc1) * N + gn0] = acc1[mt] * sc0;
        if (gn1 < N) P[sk_off + static_cast<size_t>(tc1) * N + gn1] = acc3[mt] * sc1;
      }
    }
  }
}

template <uint32_t SplitK>
__global__ __launch_bounds__(256) void sm120_w4a16_sk_reduce_kernel(
    const float* __restrict__ P,
    __nv_bfloat16* __restrict__ Y,
    uint32_t MN) {
  uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= MN) return;
  float sum = P[idx];
#pragma unroll
  for (uint32_t s = 1u; s < SplitK; ++s) {
    sum += P[static_cast<size_t>(s) * MN + idx];
  }
  Y[idx] = __float2bfloat16(sum);
}

template <uint32_t NWarps, uint32_t KWarps, uint32_t MTiles, uint32_t SplitK, int L2Policy = 0>
struct Sm120W4A16Gemv {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_fp4,
      const tvm::ffi::TensorView s_e4m3,
      const tvm::ffi::TensorView s2,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView p) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t K = static_cast<uint32_t>(x.size(1));
    const uint32_t N = static_cast<uint32_t>(w_fp4.size(0));
    if (M == 0 || N == 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    const uint32_t rows_per_cta = NWarps * 16u;
    const uint32_t grid_n = (N + rows_per_cta - 1u) / rows_per_cta;
    dim3 grid(grid_n, SplitK);
    LaunchKernel(grid, NWarps * KWarps * 32u, stream)(
        sm120_w4a16_gemv_kernel<NWarps, KWarps, MTiles, SplitK, L2Policy>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp4.data_ptr()),
        static_cast<const uint8_t*>(s_e4m3.data_ptr()),
        static_cast<const float*>(s2.data_ptr()),
        static_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<float*>(p.data_ptr()),
        M,
        N,
        K);

    if constexpr (SplitK > 1) {
      const uint32_t mn = M * N;
      LaunchKernel((mn + 255u) / 256u, 256u, stream)(
          sm120_w4a16_sk_reduce_kernel<SplitK>,
          static_cast<const float*>(p.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          mn);
    }
  }
};

}  // namespace sm120_w4a16_gemv
}  // namespace sglang
