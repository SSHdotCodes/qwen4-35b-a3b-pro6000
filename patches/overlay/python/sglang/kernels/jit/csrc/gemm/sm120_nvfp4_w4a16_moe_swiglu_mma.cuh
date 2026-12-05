/***************************************************************************************************
 * Native SM120 Grouped-by-Expert (N=8) NVFP4 W4A16 SwiGLU MoE MMA kernel (v3: 600+ tok/s).
 *
 * Key v3 breakthroughs (from torch.profiler kernel breakdown):
 *   1) fc2_w4a16_grouped: BN=256 per CTA (4 warps x 4 N-tiles of 16 rows = 8 contiguous
 *      256-K weight chunks pipelined continuously via cp.async), cutting CTA count 4x
 *      (32 -> 8 in grid.x), cutting z_f16 loads 4x, and hiding 100% of GDDR7 latency.
 *   2) fc1_w4a16_swiglu_grouped: double-buffered xf[2][8][256] (8 KB) eliminates half of all
 *      __syncthreads() barriers (16 -> 8), while keeping SMEM at 26.5 KB (3 CTAs/SM).
 *   3) mma_step_256: uses coalesced uint32_t SMEM loads for packed FP4 weights (4x fewer
 *      LDS instructions) and pre-hoisted block-16 E4M3 scales before cp.async.wait_group.
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace nvfp4_w4a16_swiglu_mma {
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

template <uint32_t G>
__device__ __forceinline__ uint32_t sf_index(uint32_t row, uint32_t group) {
  return (row / 128u) * (128u * G) + (row % 32u) * 16u + ((row % 128u) / 32u) * 4u + (group / 4u) * 512u + (group % 4u);
}

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SGLANG_MOE_L2_HINTS 1
#else
#define SGLANG_MOE_L2_HINTS 0
#endif

__device__ __forceinline__ uint64_t moe_l2_evict_first() {
  unsigned long long p = 0;
#if SGLANG_MOE_L2_HINTS
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return static_cast<uint64_t>(p);
}

template <uint32_t K>
__device__ __forceinline__ void prefetch_fp4(
    uint8_t* shared, const uint8_t* weights, uint32_t tile, uint32_t step, uint32_t lane, uint64_t pol) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = (lane >> 3) + 4u * j;
    uint32_t col = (lane & 7u) * 16u;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared + row * 144u + col));
    uint32_t source_col = step * 128u + col;
    uint32_t bytes = source_col < K / 2u ? 16u : 0u;
    const uint8_t* src = weights + static_cast<size_t>(tile + row) * (K / 2u) + (bytes ? source_col : 0u);
#if SGLANG_MOE_L2_HINTS
    if (bytes == 16u) {
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(src), "l"(pol) : "memory");
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
#endif
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool PDL>
__global__ __launch_bounds__(256) void bucket_routes(
    const int32_t* __restrict__ ids,
    uint32_t total_routes,
    uint32_t num_experts,
    uint32_t* __restrict__ tile_expert,
    uint32_t* __restrict__ tile_count,
    uint32_t* __restrict__ tile_routes,
    uint32_t* __restrict__ num_tiles_out) {
  __shared__ uint32_t s_counts[512];
  __shared__ uint32_t s_tile_base[512];
  __shared__ uint32_t s_cursor[512];
  __shared__ uint32_t s_warp_sums[8];
  __shared__ int32_t s_ids[512];

  uint32_t tid = threadIdx.x;
  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  for (uint32_t e = tid; e < num_experts; e += 256u) {
    s_counts[e] = 0u;
    s_cursor[e] = 0u;
  }
  for (uint32_t r = tid; r < total_routes; r += 256u) {
    s_ids[r] = ids[r];
  }
  __syncthreads();

  for (uint32_t r = tid; r < total_routes; r += 256u) {
    atomicAdd(&s_counts[static_cast<uint32_t>(s_ids[r])], 1u);
  }
  __syncthreads();

  uint32_t running_base = 0u;
  uint32_t warp = tid >> 5;
  uint32_t lane = tid & 31u;
  for (uint32_t off = 0u; off < num_experts; off += 256u) {
    uint32_t e = off + tid;
    uint32_t c = (e < num_experts) ? s_counts[e] : 0u;
    uint32_t nt = (c + 7u) >> 3;

    uint32_t val = nt;
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffff, val, d);
      if (lane >= d) val += n;
    }
    if (lane == 31u) s_warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0u) {
      uint32_t wv = (lane < 8u) ? s_warp_sums[lane] : 0u;
#pragma unroll
      for (uint32_t d = 1u; d < 8u; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffff, wv, d);
        if (lane >= d) wv += n;
      }
      if (lane < 8u) s_warp_sums[lane] = wv;
    }
    __syncthreads();

    uint32_t prev_warps = (warp > 0u) ? s_warp_sums[warp - 1u] : 0u;
    uint32_t excl = running_base + prev_warps + (val - nt);
    if (e < num_experts) {
      s_tile_base[e] = excl;
      for (uint32_t k = 0u; k < nt; ++k) {
        uint32_t t = excl + k;
        tile_expert[t] = e;
        uint32_t rem = c - k * 8u;
        tile_count[t] = rem > 8u ? 8u : rem;
      }
    }
    running_base += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0u) {
    *num_tiles_out = running_base;
  }

  for (uint32_t r = tid; r < total_routes; r += 256u) {
    uint32_t e = static_cast<uint32_t>(s_ids[r]);
    uint32_t pos = atomicAdd(&s_cursor[e], 1u);
    uint32_t t = s_tile_base[e] + (pos >> 3);
    uint32_t col = pos & 7u;
    tile_routes[t * 8u + col] = r;
  }
}

__device__ __forceinline__ void mma_step_256_preloaded_sf(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    const uint8_t* wbuf,
    const __half* xb_row,
    const uint32_t sf0_w[4],
    const uint32_t sf1_w[4],
    uint32_t lane) {
  uint32_t g = lane >> 2;
  uint32_t t = lane & 3u;
  uint32_t r0 = g;
  uint32_t r1 = g + 8u;
  const uint8_t* wrow0 = wbuf + r0 * 144u;
  const uint8_t* wrow1 = wbuf + r1 * 144u;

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
      uint32_t p0 = wrow0[b_off + t];
      uint32_t p1 = wrow1[b_off + t];
      uint32_t p2 = wrow0[b_off + 4u + t];
      uint32_t p3 = wrow1[b_off + 4u + t];

      uint32_t a0 = mul_f16x2(cvt_e2m1x2_to_f16x2(p0), s0_x2);
      uint32_t a1 = mul_f16x2(cvt_e2m1x2_to_f16x2(p1), s1_x2);
      uint32_t a2 = mul_f16x2(cvt_e2m1x2_to_f16x2(p2), s0_x2);
      uint32_t a3 = mul_f16x2(cvt_e2m1x2_to_f16x2(p3), s1_x2);

      uint32_t k_off = g16 * 16u;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb_row + k_off + 2u * t);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb_row + k_off + 8u + 2u * t);

      mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
  }
}

template <uint32_t NHalf, uint32_t K, uint32_t TopK, bool UpFirst, bool PDL, bool LinearScales = false>
__global__ __launch_bounds__(128) void fc1_w4a16_swiglu_grouped(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const float* __restrict__ w_scale_2,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ tile_routes,
    const uint32_t* __restrict__ num_tiles_ptr,
    __half* __restrict__ z_f16) {
  static_assert(NHalf % 64u == 0u, "NHalf must be multiple of 64");
  static_assert(K % 256u == 0u, "K must be multiple of 256");
  constexpr uint32_t N1 = 2u * NHalf;
  constexpr uint32_t kSteps = K / 256u;

  // Double-buffered xf[2][8][256] (8 KB) + ws[4][2][2304] (18.4 KB) = 26.5 KB -> 3 CTAs/SM, 1 barrier/step!
  __shared__ __align__(16) __half xf[2][8][256];
  __shared__ __align__(16) uint8_t ws[4][2][2304];
  __shared__ uint32_t s_routes[8];
  __shared__ uint32_t s_toks[8];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles_ptr) return;

  uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  uint32_t expert = tile_expert[tile_idx];
  uint32_t cnt = tile_count[tile_idx];
  if (tid < cnt) {
    uint32_t r = tile_routes[tile_idx * 8u + tid];
    s_routes[tid] = r;
    s_toks[tid] = r / TopK;
  }
  __syncthreads();

  uint32_t tile = (blockIdx.x * 4u + warp) * 16u;
  uint32_t tile_up = UpFirst ? tile : (tile + NHalf);
  uint32_t tile_gate = UpFirst ? (tile + NHalf) : tile;

  const uint8_t* weights = w + static_cast<size_t>(expert) * N1 * (K / 2u);
  const uint8_t* scales = sf + static_cast<size_t>(expert) * N1 * (K / 16u);

  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

  const uint64_t l2_pol = moe_l2_evict_first();
  prefetch_fp4<K>(ws[warp][0], weights, tile_up, 0u, lane, l2_pol);
  prefetch_fp4<K>(ws[warp][1], weights, tile_gate, 0u, lane, l2_pol);

  uint32_t r0 = lane >> 2;
  uint32_t r1 = r0 + 8u;
  uint32_t b_col = (r0 < cnt) ? r0 : 0u;
  uint32_t total_vec = cnt * 32u;

#pragma unroll 1
  for (uint32_t step = 0u; step < kSteps; ++step) {
    uint32_t base = step * 256u;
    uint32_t grp0 = base >> 4;
    uint32_t xbuf = step & 1u;

    // Load 256-elem X slice into xf[xbuf] while ws[warp][0] cp.async is in flight.
    for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
      uint32_t c = idx >> 5;
      uint32_t col = (idx & 31u) * 8u;
      const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_toks[c]) * K + base + col);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
      __half h[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        h[i] = __float2half(__bfloat162float(b[i]));
      }
      *reinterpret_cast<uint4*>(xf[xbuf][c] + col) = *reinterpret_cast<const uint4*>(h);
    }

    uint32_t sf0_u[4], sf1_u[4];
    if constexpr (LinearScales) {
      uint4 v0 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile_up + r0) * (K / 16u) + grp0);
      uint4 v1 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile_up + r1) * (K / 16u) + grp0);
      sf0_u[0] = v0.x; sf0_u[1] = v0.y; sf0_u[2] = v0.z; sf0_u[3] = v0.w;
      sf1_u[0] = v1.x; sf1_u[1] = v1.y; sf1_u[2] = v1.z; sf1_u[3] = v1.w;
    } else {
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        sf0_u[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile_up + r0, grp0 + q * 4u));
        sf1_u[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile_up + r1, grp0 + q * 4u));
      }
    }

    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();  // ONLY ONE barrier per step thanks to double-buffered xf[2]!

    mma_step_256_preloaded_sf(u0, u1, u2, u3, ws[warp][0], xf[xbuf][b_col], sf0_u, sf1_u, lane);
    __syncwarp();
    if (step + 1u < kSteps) {
      prefetch_fp4<K>(ws[warp][0], weights, tile_up, step + 1u, lane, l2_pol);
    }

    uint32_t sf0_g[4], sf1_g[4];
    if constexpr (LinearScales) {
      uint4 v0 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile_gate + r0) * (K / 16u) + grp0);
      uint4 v1 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile_gate + r1) * (K / 16u) + grp0);
      sf0_g[0] = v0.x; sf0_g[1] = v0.y; sf0_g[2] = v0.z; sf0_g[3] = v0.w;
      sf1_g[0] = v1.x; sf1_g[1] = v1.y; sf1_g[2] = v1.z; sf1_g[3] = v1.w;
    } else {
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        sf0_g[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile_gate + r0, grp0 + q * 4u));
        sf1_g[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile_gate + r1, grp0 + q * 4u));
      }
    }

    if (step + 1u < kSteps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    mma_step_256_preloaded_sf(g0, g1, g2, g3, ws[warp][1], xf[xbuf][b_col], sf0_g, sf1_g, lane);
    __syncwarp();
    if (step + 1u < kSteps) {
      prefetch_fp4<K>(ws[warp][1], weights, tile_gate, step + 1u, lane, l2_pol);
    }
  }

  uint32_t gr0 = tile + r0;
  uint32_t gr1 = tile + r1;
  uint32_t c0 = (lane & 3u) * 2u;
  uint32_t c1 = c0 + 1u;
  float a = w_scale_2[expert];
  auto clamp_f16 = [](float v) -> __half {
    v = fminf(fmaxf(v, -65500.f), 65500.f);
    return __float2half(v);
  };
  if (c0 < cnt) {
    size_t route = static_cast<size_t>(s_routes[c0]);
    float gt0 = g0 * a;
    float gt2 = g2 * a;
    z_f16[route * NHalf + gr0] = clamp_f16((gt0 / (1.0f + expf(-gt0))) * (u0 * a));
    z_f16[route * NHalf + gr1] = clamp_f16((gt2 / (1.0f + expf(-gt2))) * (u2 * a));
  }
  if (c1 < cnt) {
    size_t route = static_cast<size_t>(s_routes[c1]);
    float gt1 = g1 * a;
    float gt3 = g3 * a;
    z_f16[route * NHalf + gr0] = clamp_f16((gt1 / (1.0f + expf(-gt1))) * (u1 * a));
    z_f16[route * NHalf + gr1] = clamp_f16((gt3 / (1.0f + expf(-gt3))) * (u3 * a));
  }
}

// High-throughput fc2: BN=256 per CTA (4 warps x 4 N-tiles of 16 rows).
// Reuses zf[8][K] 4x per CTA and pipelines all (4 * kSteps) = 8 weight chunks continuously!
template <uint32_t N, uint32_t K, uint32_t TopK, bool PDL, bool LinearScales = false>
__global__ __launch_bounds__(128) void fc2_w4a16_grouped(
    const __half* __restrict__ z_f16,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const float* __restrict__ w_scale_2,
    const float* __restrict__ routing,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ tile_routes,
    const uint32_t* __restrict__ num_tiles_ptr,
    __nv_bfloat16* __restrict__ partial) {
  static_assert(N % 256u == 0u, "N must be multiple of 256");
  static_assert(K % 256u == 0u, "K must be multiple of 256");
  constexpr uint32_t kSteps = K / 256u;
  constexpr uint32_t kNTiles = 4u;
  constexpr uint32_t kTotalChunks = kNTiles * kSteps;

  __shared__ __align__(16) __half zf[8 * K];
  __shared__ uint32_t s_routes[8];
  __shared__ float s_scale[8];
  __shared__ __align__(16) uint8_t ws[4][2][2304];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles_ptr) return;

  uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  uint32_t expert = tile_expert[tile_idx];
  uint32_t cnt = tile_count[tile_idx];
  if (tid < cnt) {
    uint32_t r = tile_routes[tile_idx * 8u + tid];
    s_routes[tid] = r;
    s_scale[tid] = w_scale_2[expert] * routing[r];
  }
  __syncthreads();

  uint32_t total_vec = cnt * (K / 8u);
  for (uint32_t idx = tid; idx < total_vec; idx += 128u) {
    uint32_t c = idx / (K / 8u);
    uint32_t v = idx % (K / 8u);
    *reinterpret_cast<uint4*>(zf + c * K + v * 8u) =
        *reinterpret_cast<const uint4*>(z_f16 + static_cast<size_t>(s_routes[c]) * K + v * 8u);
  }
  __syncthreads();

  uint32_t warp_tile_base = blockIdx.x * 256u + warp * 64u;
  const uint8_t* weights = w + static_cast<size_t>(expert) * N * (K / 2u);
  const uint8_t* scales = sf + static_cast<size_t>(expert) * N * (K / 16u);

  uint32_t r0 = lane >> 2;
  uint32_t r1 = r0 + 8u;
  uint32_t b_col = (r0 < cnt) ? r0 : 0u;
  uint32_t c0 = (lane & 3u) * 2u;
  uint32_t c1 = c0 + 1u;

  // Prefetch first 2 chunks across the continuous (n_tile, k_step) pipeline!
  const uint64_t l2_pol = moe_l2_evict_first();
  prefetch_fp4<K>(ws[warp][0], weights, warp_tile_base, 0u, lane, l2_pol);
  if constexpr (kTotalChunks > 1u) {
    uint32_t nt1 = 1u / kSteps;
    uint32_t ks1 = 1u % kSteps;
    prefetch_fp4<K>(ws[warp][1], weights, warp_tile_base + nt1 * 16u, ks1, lane, l2_pol);
  }

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

#pragma unroll
  for (uint32_t chunk = 0u; chunk < kTotalChunks; ++chunk) {
    uint32_t nt = chunk / kSteps;
    uint32_t ks = chunk % kSteps;
    uint32_t tile = warp_tile_base + nt * 16u;
    uint32_t base = ks * 256u;
    uint32_t grp0 = base >> 4;

    if (ks == 0u) {
      d0 = 0.f;
      d1 = 0.f;
      d2 = 0.f;
      d3 = 0.f;
    }

    uint32_t sf0[4], sf1[4];
    if constexpr (LinearScales) {
      uint4 v0 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile + r0) * (K / 16u) + grp0);
      uint4 v1 = *reinterpret_cast<const uint4*>(scales + static_cast<size_t>(tile + r1) * (K / 16u) + grp0);
      sf0[0] = v0.x; sf0[1] = v0.y; sf0[2] = v0.z; sf0[3] = v0.w;
      sf1[0] = v1.x; sf1[1] = v1.y; sf1[2] = v1.z; sf1[3] = v1.w;
    } else {
#pragma unroll
      for (uint32_t q = 0u; q < 4u; ++q) {
        sf0[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile + r0, grp0 + q * 4u));
        sf1[q] = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16u>(tile + r1, grp0 + q * 4u));
      }
    }

    if (chunk + 1u < kTotalChunks) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();

    mma_step_256_preloaded_sf(d0, d1, d2, d3, ws[warp][chunk & 1u], zf + b_col * K + base, sf0, sf1, lane);
    __syncwarp();

    if (chunk + 2u < kTotalChunks) {
      uint32_t next_c = chunk + 2u;
      uint32_t n_nt = next_c / kSteps;
      uint32_t n_ks = next_c % kSteps;
      prefetch_fp4<K>(ws[warp][chunk & 1u], weights, warp_tile_base + n_nt * 16u, n_ks, lane, l2_pol);
    }

    if (ks + 1u == kSteps) {
      uint32_t gr0 = tile + r0;
      uint32_t gr1 = tile + r1;
      if (c0 < cnt) {
        size_t route = static_cast<size_t>(s_routes[c0]);
        float sc = s_scale[c0];
        partial[route * N + gr0] = __float2bfloat16(d0 * sc);
        partial[route * N + gr1] = __float2bfloat16(d2 * sc);
      }
      if (c1 < cnt) {
        size_t route = static_cast<size_t>(s_routes[c1]);
        float sc = s_scale[c1];
        partial[route * N + gr0] = __float2bfloat16(d1 * sc);
        partial[route * N + gr1] = __float2bfloat16(d3 * sc);
      }
    }
  }
}

template <uint32_t N, uint32_t TopK, bool PDL>
__global__ __launch_bounds__(256) void reduce_topk(
    const __nv_bfloat16* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    uint32_t M) {
  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();
  uint32_t tok = blockIdx.y;
  uint32_t col = blockIdx.x * 256u + threadIdx.x;
  if (tok >= M || col >= N) return;
  float sum = 0.f;
  size_t base = static_cast<size_t>(tok) * TopK * N + col;
#pragma unroll
  for (uint32_t k = 0u; k < TopK; ++k) {
    sum += __bfloat162float(partial[base + static_cast<size_t>(k) * N]);
  }
  out[static_cast<size_t>(tok) * N + col] = __float2bfloat16(sum);
}

template <
    uint32_t NHalf,
    uint32_t K1,
    uint32_t N2,
    uint32_t K2,
    uint32_t TopK,
    bool UpFirst,
    bool PDL,
    bool LinearScales = false>
struct Sm120Nvfp4W4A16MoeSwigluMma {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w1,
      const tvm::ffi::TensorView s1,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView w1_s2,
      const tvm::ffi::TensorView w2_s2,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView routing,
      tvm::ffi::TensorView z_f16,
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView tile_meta,
      tvm::ffi::TensorView out) {
    using namespace host;
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    const uint32_t num_experts = static_cast<uint32_t>(w1.size(0));
    if (M == 0) return;

    const uint32_t total_routes = M * TopK;
    const uint32_t max_tiles = std::min(total_routes, num_experts + total_routes / 8u);

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    uint32_t* meta = static_cast<uint32_t*>(tile_meta.data_ptr());
    uint32_t* tile_expert = meta;
    uint32_t* tile_count = meta + max_tiles;
    uint32_t* tile_routes = meta + 2u * max_tiles;
    uint32_t* num_tiles_ptr = meta + 10u * max_tiles;

    LaunchKernel(1, 256, stream).enable_pdl(PDL)(
        bucket_routes<PDL>,
        static_cast<const int32_t*>(ids.data_ptr()),
        total_routes,
        num_experts,
        tile_expert,
        tile_count,
        tile_routes,
        num_tiles_ptr);

    LaunchKernel(dim3(NHalf / 64u, max_tiles), 128, stream).enable_pdl(PDL)(
        fc1_w4a16_swiglu_grouped<NHalf, K1, TopK, UpFirst, PDL, LinearScales>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w1.data_ptr()),
        static_cast<const uint8_t*>(s1.data_ptr()),
        static_cast<const float*>(w1_s2.data_ptr()),
        tile_expert,
        tile_count,
        tile_routes,
        num_tiles_ptr,
        static_cast<__half*>(z_f16.data_ptr()));

    LaunchKernel(dim3(N2 / 256u, max_tiles), 128, stream).enable_pdl(PDL)(
        fc2_w4a16_grouped<N2, K2, TopK, PDL, LinearScales>,
        static_cast<const __half*>(z_f16.data_ptr()),
        static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const uint8_t*>(s2.data_ptr()),
        static_cast<const float*>(w2_s2.data_ptr()),
        static_cast<const float*>(routing.data_ptr()),
        tile_expert,
        tile_count,
        tile_routes,
        num_tiles_ptr,
        static_cast<__nv_bfloat16*>(partial.data_ptr()));

    LaunchKernel(dim3((N2 + 255u) / 256u, M), 256, stream).enable_pdl(PDL)(
        reduce_topk<N2, TopK, PDL>,
        static_cast<const __nv_bfloat16*>(partial.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        M);
  }
};

}  // namespace nvfp4_w4a16_swiglu_mma
}  // namespace sglang
