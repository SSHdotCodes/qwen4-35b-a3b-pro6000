/***************************************************************************************************
 * Native SM120 Grouped-by-Expert (N=8) NVFP4 SwiGLU MoE MMA kernel.
 * Adapted from sglang/kernels/jit/csrc/gemm/sm120_nvfp4_moe_mtp_mma.cuh (BSD-3-Clause).
 *
 * Groups routes sharing the same expert into tiles of up to 8 tokens so all 8 N-columns of
 * SM120's native PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
 * execute in a single pass over each active expert's weights.
 *
 * 100% CUDA-graph safe (fixed max_tiles grid with early-exit on device num_tiles).
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {
namespace nvfp4_swiglu_mma {
using namespace device;

__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t fp4x2(float hi, float lo) {
  uint32_t d;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }"
               : "=r"(d)
               : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ void quantize16(
    const float* v, uint32_t& q0, uint32_t& q1, uint8_t& sf, float global) {
  float amax = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < 16; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  __nv_fp8_e4m3 f(global * (amax * rcp(6.f)));
  sf = f.__x;
  float scale = amax != 0.f ? rcp(static_cast<float>(f) * rcp(global)) : 0.f;
  q0 = 0;
  q1 = 0;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    q0 |= fp4x2(v[2 * i + 1] * scale, v[2 * i] * scale) << (8 * i);
    q1 |= fp4x2(v[8 + 2 * i + 1] * scale, v[8 + 2 * i] * scale) << (8 * i);
  }
}

template <uint32_t G>
__device__ __forceinline__ uint32_t sf_index(uint32_t row, uint32_t group) {
  return (row / 128) * (128 * G) + (row % 32) * 16 + ((row % 128) / 32) * 4 + (group / 4) * 512 + group % 4;
}

__device__ __forceinline__ void mma(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

template <uint32_t K>
__device__ __forceinline__ void prefetch(
    uint8_t* shared, const uint8_t* weights, uint32_t tile, uint32_t step, uint32_t lane) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t row = lane / 8 + 4 * j, col = (lane % 8) * 16;
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared + row * 144 + col));
    uint32_t source_col = step * 128 + col;
    uint32_t bytes = source_col < K / 2 ? 16 : 0;
    const uint8_t* src = weights + static_cast<size_t>(tile + row) * (K / 2) + (bytes ? source_col : 0);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_a(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const uint8_t* shared, uint32_t lane) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(shared + (lane % 16) * 144 + (lane / 16) * 16));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(addr)
               : "memory");
}

// Single-CTA bucketizer: groups total_routes (<= 512) by expert (E <= 512) into N<=8 tiles.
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

  for (uint32_t e = tid; e < num_experts; e += 256) {
    s_counts[e] = 0;
    s_cursor[e] = 0;
  }
  for (uint32_t r = tid; r < total_routes; r += 256) {
    s_ids[r] = ids[r];
  }
  __syncthreads();

  for (uint32_t r = tid; r < total_routes; r += 256) {
    atomicAdd(&s_counts[static_cast<uint32_t>(s_ids[r])], 1u);
  }
  __syncthreads();

  // Prefix sum over expert tile counts: tiles_for_e = (count + 7) >> 3.
  // Supports num_experts <= 512 (2 passes of 256 threads).
  uint32_t running_base = 0;
  uint32_t warp = tid >> 5;
  uint32_t lane = tid & 31;
  for (uint32_t off = 0; off < num_experts; off += 256) {
    uint32_t e = off + tid;
    uint32_t c = (e < num_experts) ? s_counts[e] : 0u;
    uint32_t nt = (c + 7u) >> 3;

    // Inclusive warp scan
    uint32_t val = nt;
#pragma unroll
    for (uint32_t d = 1; d < 32; d <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffff, val, d);
      if (lane >= d) val += n;
    }
    if (lane == 31) s_warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
      uint32_t wv = (lane < 8) ? s_warp_sums[lane] : 0u;
#pragma unroll
      for (uint32_t d = 1; d < 8; d <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffff, wv, d);
        if (lane >= d) wv += n;
      }
      if (lane < 8) s_warp_sums[lane] = wv;
    }
    __syncthreads();

    uint32_t prev_warps = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
    uint32_t excl = running_base + prev_warps + (val - nt);
    if (e < num_experts) {
      s_tile_base[e] = excl;
      for (uint32_t k = 0; k < nt; ++k) {
        uint32_t t = excl + k;
        tile_expert[t] = e;
        uint32_t rem = c - k * 8u;
        tile_count[t] = rem > 8u ? 8u : rem;
      }
    }
    running_base += s_warp_sums[7];
    __syncthreads();
  }

  if (tid == 0) {
    *num_tiles_out = running_base;
  }

  for (uint32_t r = tid; r < total_routes; r += 256) {
    uint32_t e = static_cast<uint32_t>(s_ids[r]);
    uint32_t pos = atomicAdd(&s_cursor[e], 1u);
    uint32_t t = s_tile_base[e] + (pos >> 3);
    uint32_t col = pos & 7u;
    tile_routes[t * 8u + col] = r;
  }
}

template <uint32_t NHalf, uint32_t K, uint32_t TopK, bool UpFirst, bool PDL>
__global__ __launch_bounds__(128) void fc1_swiglu_grouped(
    const bf16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const float* __restrict__ alpha,
    const float* __restrict__ global1,
    const float* __restrict__ global2,
    uint32_t g1_len,
    uint32_t g2_len,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ tile_routes,
    const uint32_t* __restrict__ num_tiles_ptr,
    uint32_t* __restrict__ z,
    uint8_t* __restrict__ zsf) {
  static_assert(NHalf % 64 == 0, "NHalf must be multiple of 64");
  static_assert(K % 256 == 0, "K must be multiple of 256");
  constexpr uint32_t N1 = 2 * NHalf;
  constexpr uint32_t kSteps = K / 256;

  __shared__ uint32_t xq[8][K / 8];
  __shared__ uint8_t xs[8][K / 16];
  __shared__ uint32_t s_routes[8];
  __shared__ float act[4][8][16];
  __shared__ __align__(16) uint8_t ws[4][2][2304];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles_ptr) return;

  uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t expert = tile_expert[tile_idx];
  uint32_t cnt = tile_count[tile_idx];
  if (tid < cnt) {
    s_routes[tid] = tile_routes[tile_idx * 8u + tid];
  }
  __syncthreads();

  float g1_val = (g1_len == 1) ? global1[0] : global1[expert];

  // Quantize x for all cnt (1..8) routes in this expert tile using vectorized 16B loads.
  for (uint32_t c = 0; c < cnt; ++c) {
    uint32_t tok = s_routes[c] / TopK;
    for (uint32_t g = tid; g < K / 16; g += 128) {
      const uint4* xptr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * K + g * 16);
      uint4 v0 = xptr[0];
      uint4 v1 = xptr[1];
      const bf16_t* b0 = reinterpret_cast<const bf16_t*>(&v0);
      const bf16_t* b1 = reinterpret_cast<const bf16_t*>(&v1);
      float v[16];
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        v[i] = static_cast<float>(b0[i]);
        v[8 + i] = static_cast<float>(b1[i]);
      }
      quantize16(v, xq[c][2 * g], xq[c][2 * g + 1], xs[c][g], g1_val);
    }
  }
  __syncthreads();

  uint32_t tile = (blockIdx.x * 4 + warp) * 16;
  uint32_t tile_up = UpFirst ? tile : (tile + NHalf);
  uint32_t tile_gate = UpFirst ? (tile + NHalf) : tile;

  const uint8_t* weights = w + static_cast<size_t>(expert) * N1 * (K / 2);
  const uint8_t* scales = sf + static_cast<size_t>(expert) * N1 * (K / 16);

  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

  prefetch<K>(ws[warp][0], weights, tile_up, 0, lane);
  prefetch<K>(ws[warp][1], weights, tile_gate, 0, lane);

  uint32_t row_off = (lane >> 2) + (lane & 1u) * 8u;
  uint32_t b_col = (lane >> 2) < cnt ? (lane >> 2) : 0u;
  uint32_t b_koff = lane & 3u;

#pragma unroll 1
  for (uint32_t step = 0; step < kSteps; ++step) {
    uint32_t base = step * 256;
    // Hoist all 4 up scale loads to overlap with cp.async wait
    uint32_t sau0 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_up + row_off, (base + 0) / 16));
    uint32_t sau1 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_up + row_off, (base + 64) / 16));
    uint32_t sau2 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_up + row_off, (base + 128) / 16));
    uint32_t sau3 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_up + row_off, (base + 192) / 16));
    uint32_t sau[4] = {sau0, sau1, sau2, sau3};

    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
#pragma unroll
    for (uint32_t ii = 0; ii < 4; ++ii) {
      uint32_t inner = ii * 64;
      uint32_t k = base + inner;
      uint32_t a0, a1, a2, a3;
      load_a(a0, a1, a2, a3, ws[warp][0] + inner / 2, lane);
      uint32_t sb = *reinterpret_cast<const uint32_t*>(xs[b_col] + k / 16);
      mma(u0, u1, u2, u3, a0, a1, a2, a3, xq[b_col][k / 8 + b_koff], xq[b_col][k / 8 + b_koff + 4], sau[ii], sb);
    }
    __syncwarp();
    if (step + 1 < kSteps) {
      prefetch<K>(ws[warp][0], weights, tile_up, step + 1, lane);
    }

    // Hoist all 4 gate scale loads
    uint32_t sag0 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_gate + row_off, (base + 0) / 16));
    uint32_t sag1 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_gate + row_off, (base + 64) / 16));
    uint32_t sag2 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_gate + row_off, (base + 128) / 16));
    uint32_t sag3 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile_gate + row_off, (base + 192) / 16));
    uint32_t sag[4] = {sag0, sag1, sag2, sag3};

    if (step + 1 < kSteps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
#pragma unroll
    for (uint32_t ii = 0; ii < 4; ++ii) {
      uint32_t inner = ii * 64;
      uint32_t k = base + inner;
      uint32_t a0, a1, a2, a3;
      load_a(a0, a1, a2, a3, ws[warp][1] + inner / 2, lane);
      uint32_t sb = *reinterpret_cast<const uint32_t*>(xs[b_col] + k / 16);
      mma(g0, g1, g2, g3, a0, a1, a2, a3, xq[b_col][k / 8 + b_koff], xq[b_col][k / 8 + b_koff + 4], sag[ii], sb);
    }
    __syncwarp();
    if (step + 1 < kSteps) {
      prefetch<K>(ws[warp][1], weights, tile_gate, step + 1, lane);
    }
  }

  // SM80_16x8_Row output mapping:
  // d0: (r0, c0), d1: (r0, c1), d2: (r1, c0), d3: (r1, c1)
  uint32_t r0 = lane >> 2;
  uint32_t r1 = r0 + 8u;
  uint32_t c0 = (lane & 3u) * 2u;
  uint32_t c1 = c0 + 1u;
  float a = alpha[expert];
  if (c0 < cnt) {
    float gt0 = g0 * a;
    float gt2 = g2 * a;
    act[warp][c0][r0] = (gt0 / (1.0f + expf(-gt0))) * (u0 * a);
    act[warp][c0][r1] = (gt2 / (1.0f + expf(-gt2))) * (u2 * a);
  }
  if (c1 < cnt) {
    float gt1 = g1 * a;
    float gt3 = g3 * a;
    act[warp][c1][r0] = (gt1 / (1.0f + expf(-gt1))) * (u1 * a);
    act[warp][c1][r1] = (gt3 / (1.0f + expf(-gt3))) * (u3 * a);
  }
  __syncwarp();
  if (lane < cnt) {
    float g2_val = (g2_len == 1) ? global2[0] : global2[expert];
    size_t route = static_cast<size_t>(s_routes[lane]);
    size_t qoff = route * (NHalf / 8) + tile / 8;
    size_t soff = route * (NHalf / 16) + tile / 16;
    quantize16(act[warp][lane], z[qoff], z[qoff + 1], zsf[soff], g2_val);
  }
}

template <uint32_t N, uint32_t K, uint32_t TopK, bool PDL>
__global__ __launch_bounds__(128) void fc2_grouped(
    const uint32_t* __restrict__ z,
    const uint8_t* __restrict__ zs,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const float* __restrict__ alpha,
    const float* __restrict__ routing,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ tile_routes,
    const uint32_t* __restrict__ num_tiles_ptr,
    bf16_t* __restrict__ partial) {
  static_assert(N % 64 == 0, "N must be multiple of 64");
  static_assert(K % 256 == 0, "K must be multiple of 256");
  constexpr uint32_t kSteps = K / 256;

  __shared__ uint32_t zq[8][K / 8];
  __shared__ uint8_t zqs[8][K / 16];
  __shared__ uint32_t s_routes[8];
  __shared__ float s_scale[8];
  __shared__ __align__(16) uint8_t ws[4][2][2304];

  PDLTriggerSecondary<PDL>();
  PDLWaitPrimary<PDL>();

  uint32_t tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles_ptr) return;

  uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t expert = tile_expert[tile_idx];
  uint32_t cnt = tile_count[tile_idx];
  if (tid < cnt) {
    uint32_t r = tile_routes[tile_idx * 8u + tid];
    s_routes[tid] = r;
    s_scale[tid] = alpha[expert] * routing[r];
  }
  __syncthreads();

  // Cooperatively cache zq and zqs for all cnt routes in shared memory.
  uint32_t total_z = cnt * (K / 8);
  for (uint32_t idx = tid; idx < total_z; idx += 128) {
    uint32_t c = idx / (K / 8);
    uint32_t q = idx % (K / 8);
    zq[c][q] = z[static_cast<size_t>(s_routes[c]) * (K / 8) + q];
  }
  uint32_t total_zs = cnt * (K / 16);
  for (uint32_t idx = tid; idx < total_zs; idx += 128) {
    uint32_t c = idx / (K / 16);
    uint32_t s = idx % (K / 16);
    zqs[c][s] = zs[static_cast<size_t>(s_routes[c]) * (K / 16) + s];
  }
  __syncthreads();

  uint32_t tile = (blockIdx.x * 4 + warp) * 16;
  uint32_t row_off = (lane >> 2) + (lane & 1u) * 8u;
  uint32_t b_col = (lane >> 2) < cnt ? (lane >> 2) : 0u;
  uint32_t b_koff = lane & 3u;

  const uint8_t* weights = w + static_cast<size_t>(expert) * N * (K / 2);
  const uint8_t* scales = sf + static_cast<size_t>(expert) * N * (K / 16);

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  prefetch<K>(ws[warp][0], weights, tile, 0, lane);
  if constexpr (kSteps > 1) {
    prefetch<K>(ws[warp][1], weights, tile, 1, lane);
  }

#pragma unroll
  for (uint32_t step = 0; step < kSteps; ++step) {
    uint32_t base = step * 256;
    uint32_t sa0 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile + row_off, (base + 0) / 16));
    uint32_t sa1 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile + row_off, (base + 64) / 16));
    uint32_t sa2 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile + row_off, (base + 128) / 16));
    uint32_t sa3 = *reinterpret_cast<const uint32_t*>(scales + sf_index<K / 16>(tile + row_off, (base + 192) / 16));
    uint32_t sa[4] = {sa0, sa1, sa2, sa3};

    if (step + 1 < kSteps) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
#pragma unroll
    for (uint32_t ii = 0; ii < 4; ++ii) {
      uint32_t inner = ii * 64;
      uint32_t k = base + inner;
      uint32_t a0, a1, a2, a3;
      load_a(a0, a1, a2, a3, ws[warp][step % 2] + inner / 2, lane);
      uint32_t sb = *reinterpret_cast<const uint32_t*>(zqs[b_col] + k / 16);
      mma(d0, d1, d2, d3, a0, a1, a2, a3, zq[b_col][k / 8 + b_koff], zq[b_col][k / 8 + b_koff + 4], sa[ii], sb);
    }
    __syncwarp();
    if (step + 2 < kSteps) {
      prefetch<K>(ws[warp][step % 2], weights, tile, step + 2, lane);
    }
  }

  uint32_t r0 = tile + (lane >> 2);
  uint32_t r1 = r0 + 8u;
  uint32_t c0 = (lane & 3u) * 2u;
  uint32_t c1 = c0 + 1u;
  if (c0 < cnt) {
    size_t base_out = static_cast<size_t>(s_routes[c0]) * N;
    float sc = s_scale[c0];
    partial[base_out + r0] = cast<bf16_t>(d0 * sc);
    partial[base_out + r1] = cast<bf16_t>(d2 * sc);
  }
  if (c1 < cnt) {
    size_t base_out = static_cast<size_t>(s_routes[c1]) * N;
    float sc = s_scale[c1];
    partial[base_out + r0] = cast<bf16_t>(d1 * sc);
    partial[base_out + r1] = cast<bf16_t>(d3 * sc);
  }
}

template <uint32_t N, uint32_t TopK, bool PDL>
__global__ void reduce(const bf16_t* __restrict__ partial, bf16_t* __restrict__ out, uint32_t rows) {
  PDLTriggerSecondary<PDL>();
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  PDLWaitPrimary<PDL>();
  if (i < rows * N) {
    uint32_t token = i / N, col = i % N;
    float value = 0.f;
#pragma unroll
    for (uint32_t slot = 0; slot < TopK; ++slot)
      value += static_cast<float>(partial[(static_cast<size_t>(token) * TopK + slot) * N + col]);
    out[i] = cast<bf16_t>(value);
  }
}

}  // namespace nvfp4_swiglu_mma

template <uint32_t NHalf, uint32_t K1, uint32_t N2, uint32_t K2, uint32_t TopK, bool UpFirst, bool PDL>
struct Sm120Nvfp4MoeSwigluMma {
  static_assert(K2 == NHalf, "K2 must equal NHalf");
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w1,
      tvm::ffi::TensorView s1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView s2,
      tvm::ffi::TensorView a1,
      tvm::ffi::TensorView a2,
      tvm::ffi::TensorView g1,
      tvm::ffi::TensorView g2,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView routing,
      tvm::ffi::TensorView z,
      tvm::ffi::TensorView zs,
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView tile_meta,
      tvm::ffi::TensorView out) {
    using namespace host;
    using namespace device;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"token_rows"};
    auto num_experts = SymbolicSize{"num_experts"};
    auto g1_sz = SymbolicSize{"g1_len"};
    auto g2_sz = SymbolicSize{"g2_len"};
    auto meta_sz = SymbolicSize{"meta_len"};

    TensorMatcher({rows, K1}).with_dtype<bf16_t>().with_device(dev).verify(x);
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t total_routes = M * TopK;
    CHECK_HOST(M >= 1 && total_routes <= 512) << "Expected 1 <= M and M * TopK <= 512";

    TensorMatcher({num_experts, 2 * NHalf, K1 / 2}).with_dtype<uint8_t>().with_device(dev).verify(w1);
    const uint32_t E = static_cast<uint32_t>(num_experts.unwrap());
    CHECK_HOST(E <= 512) << "Expected num_experts <= 512";
    TensorMatcher({E, N2, K2 / 2}).with_dtype<uint8_t>().with_device(dev).verify(w2);
    TensorMatcher({static_cast<int64_t>(E) * 2 * NHalf * (K1 / 16)}).with_dtype<uint8_t>().with_device(dev).verify(s1);
    TensorMatcher({static_cast<int64_t>(E) * N2 * (K2 / 16)}).with_dtype<uint8_t>().with_device(dev).verify(s2);
    TensorMatcher({E}).with_dtype<float>().with_device(dev).verify(a1).verify(a2);
    TensorMatcher({g1_sz}).with_dtype<float>().with_device(dev).verify(g1);
    TensorMatcher({g2_sz}).with_dtype<float>().with_device(dev).verify(g2);
    const uint32_t g1_len = static_cast<uint32_t>(g1_sz.unwrap());
    const uint32_t g2_len = static_cast<uint32_t>(g2_sz.unwrap());
    CHECK_HOST(g1_len == 1 || g1_len == E) << "g1_len must be 1 or E";
    CHECK_HOST(g2_len == 1 || g2_len == E) << "g2_len must be 1 or E";
    TensorMatcher({M, TopK}).with_dtype<int32_t>().with_device(dev).verify(ids);
    TensorMatcher({M, TopK}).with_dtype<float>().with_device(dev).verify(routing);
    TensorMatcher({static_cast<int64_t>(total_routes) * (NHalf / 8)}).with_dtype<int32_t>().with_device(dev).verify(z);
    TensorMatcher({static_cast<int64_t>(total_routes) * (NHalf / 16)}).with_dtype<uint8_t>().with_device(dev).verify(zs);
    TensorMatcher({static_cast<int64_t>(total_routes) * N2}).with_dtype<bf16_t>().with_device(dev).verify(partial);
    TensorMatcher({meta_sz}).with_dtype<int32_t>().with_device(dev).verify(tile_meta);
    TensorMatcher({M, N2}).with_dtype<bf16_t>().with_device(dev).verify(out);

    // Worst-case tile count: every route hits a distinct expert, or capped by E + total_routes/8.
    const uint32_t max_tiles = total_routes < (E + total_routes / 8) ? total_routes : (E + total_routes / 8);
    CHECK_HOST(static_cast<uint32_t>(meta_sz.unwrap()) >= max_tiles * 10 + 1) << "tile_meta buffer too small";

    uint32_t* meta_base = reinterpret_cast<uint32_t*>(tile_meta.data_ptr());
    uint32_t* num_tiles_ptr = meta_base;
    uint32_t* tile_expert = meta_base + 1;
    uint32_t* tile_count = tile_expert + max_tiles;
    uint32_t* tile_routes = tile_count + max_tiles;

    LaunchKernel(1, 256, dev.unwrap())
        .enable_pdl(PDL)(
            nvfp4_swiglu_mma::bucket_routes<PDL>,
            static_cast<const int32_t*>(ids.data_ptr()),
            total_routes,
            E,
            tile_expert,
            tile_count,
            tile_routes,
            num_tiles_ptr);
    LaunchKernel({NHalf / 64, max_tiles, 1}, 128, dev.unwrap())
        .enable_pdl(PDL)(
            nvfp4_swiglu_mma::fc1_swiglu_grouped<NHalf, K1, TopK, UpFirst, PDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const uint8_t*>(w1.data_ptr()),
            static_cast<const uint8_t*>(s1.data_ptr()),
            static_cast<const float*>(a1.data_ptr()),
            static_cast<const float*>(g1.data_ptr()),
            static_cast<const float*>(g2.data_ptr()),
            g1_len,
            g2_len,
            tile_expert,
            tile_count,
            tile_routes,
            num_tiles_ptr,
            static_cast<uint32_t*>(z.data_ptr()),
            static_cast<uint8_t*>(zs.data_ptr()));
    LaunchKernel({N2 / 64, max_tiles, 1}, 128, dev.unwrap())
        .enable_pdl(PDL)(
            nvfp4_swiglu_mma::fc2_grouped<N2, K2, TopK, PDL>,
            static_cast<const uint32_t*>(z.data_ptr()),
            static_cast<const uint8_t*>(zs.data_ptr()),
            static_cast<const uint8_t*>(w2.data_ptr()),
            static_cast<const uint8_t*>(s2.data_ptr()),
            static_cast<const float*>(a2.data_ptr()),
            static_cast<const float*>(routing.data_ptr()),
            tile_expert,
            tile_count,
            tile_routes,
            num_tiles_ptr,
            static_cast<bf16_t*>(partial.data_ptr()));
    LaunchKernel({(M * N2 + 255) / 256}, 256, dev.unwrap())
        .enable_pdl(PDL)(
            nvfp4_swiglu_mma::reduce<N2, TopK, PDL>,
            static_cast<const bf16_t*>(partial.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M);
  }
};

}  // namespace sglang
