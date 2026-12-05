/***************************************************************************************************
 * Native SM120 2-Kernel NVFP4 W4A16 MoE Decode (1 <= M <= 8) with Blackwell L2 Evict-First Hints,
 * Native BF16 E2M1x2 Dequant + MMA, Inline Warp-Ballot Expert Dedup, and PDL W2 Prefetch.
 *
 * Adapted for SGLang from qwengine:src/kernels/moe/moe_decode.cu (Apache-2.0) and
 * ingine:native/src/kernels/moe/moe.cu (Apache-2.0):
 *   - Eliminates separate bucket_routes and reduce_topk kernels (4 launches -> 2 launches/layer).
 *   - Zero SMEM weight staging: double-buffered register Frag via ld.global.nc.L1::no_allocate
 *     with L2::evict_first + L2::256B so MoE weights never evict L2-resident draft head / KV.
 *   - Native BF16 cvt.rn.bf16x2.e2m1x2 + __hmul2 + mma.m16n8k16.bf16 (no FP16 conversion/clamp).
 *   - Supports SGLang's non-interleaved [up, gate] (or [gate, up]) w13 layout with zero repacking
 *     by mapping even/odd lane-groups to gate/up halves with +4 row stride.
 *   - Expects linear row-major E4M3 block-16 scales [E, N, K/16] (1 coalesced u16 load/32 elems).
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace sglang {
namespace sm120_qw_nvfp4_moe_decode {
using namespace device;

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SGLANG_SM120_L2_HINTS 1
#else
#define SGLANG_SM120_L2_HINTS 0
#endif

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
  unsigned long long p = 0;
#if SGLANG_SM120_L2_HINTS
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return static_cast<uint64_t>(p);
}

__device__ __forceinline__ uint4 ld_stream_evict_first(const void* p, uint64_t pol) {
  uint4 v;
#if SGLANG_SM120_L2_HINTS
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ uint16_t ld_scale2_evict_first(const void* p, uint64_t pol) {
  uint16_t v;
#if SGLANG_SM120_L2_HINTS
  asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_dep_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ int ld_dep_i32(const int* p) {
  int v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float ld_dep_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int pdl_load_settled_i32(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

struct ChunkNvfp4 {
  uint4 q;     // 32 E2M1 codes (16 bytes)
  uint16_t s;  // 2 E4M3 block-16 scales
};

__device__ __forceinline__ ChunkNvfp4 load_chunk(
    const uint8_t* codes, const uint8_t* scales, int c, uint64_t pol) {
  ChunkNvfp4 ch;
  ch.q = ld_stream_evict_first(codes + 16 * c, pol);
  ch.s = ld_scale2_evict_first(scales + 2 * c, pol);
  return ch;
}

__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ void bf16x2_from_e2m1x4(uint32_t w, uint32_t (&b)[4]) {
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
      "}"
      : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
      : "r"(w));
}

__device__ __forceinline__ void decode_nvfp4_bf16(const ChunkNvfp4& ch, uint32_t (&o)[16]) {
  const uint32_t s2 = f16x2_from_e4m3x2(ch.s);
  const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&s2));
  const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
  const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
  const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t h[4];
    bf16x2_from_e2m1x4(words[w], h);
    const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const __nv_bfloat162 cs = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
      o[4 * w + b] = *reinterpret_cast<const uint32_t*>(&cs);
    }
  }
}

__device__ __forceinline__ void mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Frag {
  ChunkNvfp4 r0, r1;
  uint32_t x[16];
};

template <int K, int RowStride>
__device__ __forceinline__ void load_w(
    Frag& f, const uint8_t* codes, const uint8_t* scales, int c, uint64_t pol) {
  constexpr int CB = K / 2;
  constexpr int SB = K / 16;
  f.r0 = load_chunk(codes, scales, c, pol);
  f.r1 = load_chunk(codes + RowStride * CB, scales + RowStride * SB, c, pol);
}

__device__ __forceinline__ void load_x(Frag& f, const __nv_bfloat16* xrow, int c) {
  if (xrow) {
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 q = ld_dep_u4(xp + 16 * v);
      f.x[4 * v] = q.x;
      f.x[4 * v + 1] = q.y;
      f.x[4 * v + 2] = q.z;
      f.x[4 * v + 3] = q.w;
    }
  } else {
#pragma unroll
    for (int v = 0; v < 16; ++v) f.x[v] = 0;
  }
}

__device__ __forceinline__ void mma_frag(const Frag& f, float (&d)[4]) {
  uint32_t a[16], b[16];
  decode_nvfp4_bf16(f.r0, a);
  decode_nvfp4_bf16(f.r1, b);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[2 * i], f.x[2 * i + 1]);
  }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
  const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
  const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
  return uint64_t(m0) | (uint64_t(m1) << 32);
}

// --------------------------------------------------------------------------------------- moe_up
// Non-interleaved [up, gate] (UpFirst=true) or [gate, up] (UpFirst=false) layout, zero repacking.
// Even lane-groups (g = 0,2,4,6) compute gate rows [tile*8 + g/2, tile*8 + g/2 + 4].
// Odd  lane-groups (g = 1,3,5,7) compute matching up rows [tile*8 + g/2, tile*8 + g/2 + 4].
template <int H, int I, int TOPK, bool UpFirst, bool PDL>
__global__ void __launch_bounds__(4 * 32, 6) moe_up_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ idx,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    const float* __restrict__ gate_factor,
    const float* __restrict__ up_factor,
    int M,
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int K = H;
  constexpr int R = 2 * I;
  constexpr int CB = K / 2;
  constexpr int SB = K / 16;
  constexpr int TILE = 16;
  constexpr int UP_WARPS = 4;
  constexpr int UP_ITERS = (K / 128) / UP_WARPS;
  static_assert(TOPK == 8, "TOPK must be 8");
  static_assert((K % (128 * UP_WARPS)) == 0, "H must be multiple of 512");
  static_assert((I % 8) == 0, "I must be multiple of 8");

  __shared__ float red[UP_WARPS][32][4];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile = blockIdx.x;
  const int slot = blockIdx.y;
  const int nslots = M * TOPK;

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  const int lo = lane < nslots ? ld_dep_i32(idx + lane) : -1;
  const int hi = lane + 32 < nslots ? ld_dep_i32(idx + lane + 32) : -1;
  const int e = ld_dep_i32(idx + slot);
  const uint64_t mask = slot_mask(e, lo, hi);
  if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

  const int is_up = g & 1;
  const int half_off = is_up ? (UpFirst ? 0 : I) : (UpFirst ? I : 0);
  const int p_local = tile * (TILE / 2) + (g >> 1);
  const size_t row = static_cast<size_t>(e) * R + half_off + p_local;

  const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
  const __nv_bfloat16* xrow = on ? (x + static_cast<size_t>(g) * K) : nullptr;
  const float factor = is_up ? up_factor[e] : gate_factor[e];
  const uint64_t wpol = l2_policy_evict_first();
  const uint8_t* wrow = w + row * CB;
  const uint8_t* wsrow = ws + row * SB;

  float d[4] = {0.f, 0.f, 0.f, 0.f};
  Frag nxt;
  const int c0 = 4 * warp + t;
  load_w<K, 4>(nxt, wrow, wsrow, c0, wpol);
  load_x(nxt, xrow, c0);
#pragma unroll
  for (int it = 0; it < UP_ITERS; ++it) {
    const Frag cur = nxt;
    if (it + 1 < UP_ITERS) {
      const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
      load_w<K, 4>(nxt, wrow, wsrow, cn, wpol);
      load_x(nxt, xrow, cn);
    }
    mma_frag(cur, d);
  }

#pragma unroll
  for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
  __syncthreads();
  if (warp == 0) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
      for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] *= factor;
    const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
    const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
    const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
    const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
    if ((g & 1) == 0) {
      const int p0 = tile * (TILE / 2) + (g >> 1);
      const int p1 = p0 + 4;
      const int n0 = 2 * t;
      const int n1 = 2 * t + 1;
      uint32_t km0 = n0 < M ? uint32_t(mask >> (8 * n0)) & 0xffu : 0u;
      if (km0) {
        const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
        const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
        while (km0) {
          const int k = __ffs(km0) - 1;
          km0 &= km0 - 1;
          const size_t base = (static_cast<size_t>(n0) * TOPK + k) * I;
          act_out[base + p0] = a0;
          act_out[base + p1] = a2;
        }
      }
      uint32_t km1 = n1 < M ? uint32_t(mask >> (8 * n1)) & 0xffu : 0u;
      if (km1) {
        const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
        const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
        while (km1) {
          const int k = __ffs(km1) - 1;
          km1 &= km1 - 1;
          const size_t base = (static_cast<size_t>(n1) * TOPK + k) * I;
          act_out[base + p0] = a1;
          act_out[base + p1] = a3;
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------- moe_down
template <int H, int I, int TOPK, int MaxM, bool PDL>
__global__ void __launch_bounds__((I / 128) * 4 * 32) moe_down_decode_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int* __restrict__ idx,
    const float* __restrict__ wts,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    const float* __restrict__ wfactor,
    int M,
    __nv_bfloat16* __restrict__ out) {
  constexpr int K = I;
  constexpr int R = H;
  constexpr int CB = K / 2;
  constexpr int SB = K / 16;
  constexpr int TILE = 16;
  constexpr int DOWN_GROUPS = K / 128;
  constexpr int DOWN_PAR = 4;
  constexpr int DOWN_WARPS = DOWN_GROUPS * DOWN_PAR;
  constexpr int kPartStages = 2;
  constexpr int kYbufStride = TILE + 2;  // zero bank conflicts on epilogue reads
  static_assert(TOPK == 8, "TOPK must be 8");
  static_assert((K % 128) == 0, "I must be multiple of 128");
  static_assert((R % TILE) == 0, "H must be multiple of 16");

  __shared__ float part[kPartStages][DOWN_WARPS][32][4];
  __shared__ float ybuf[MaxM][TOPK][kYbufStride];
  __shared__ int uexp[TOPK * MaxM];
  __shared__ unsigned long long umask[TOPK * MaxM];
  __shared__ int nuniq;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile = blockIdx.x;
  const int nslots = M * TOPK;

  if (warp == 0) {
    // idx was settled before moe_up triggered PDL, so read ahead of pdl_wait() to prefetch W2!
    const int lo = lane < nslots ? pdl_load_settled_i32(idx + lane) : -1;
    const int hi = (MaxM > 4 && lane + 32 < nslots) ? pdl_load_settled_i32(idx + lane + 32) : -1;
    uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
    int u = 0;
    for (; remaining; ++u) {
      const int s = __ffsll(static_cast<long long>(remaining)) - 1;
      const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
      const uint64_t mask = slot_mask(e, lo, hi);
      remaining &= ~mask;
      if (lane == 0) {
        uexp[u] = e;
        umask[u] = mask;
      }
    }
    if (lane == 0) nuniq = u;
  }
  __syncthreads();

  const int U = nuniq;
  const int p = warp / DOWN_GROUPS;
  const int c = 4 * (warp % DOWN_GROUPS) + t;
  auto xrow = [&](int u) -> const __nv_bfloat16* {
    const uint32_t kmask = g < M ? uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
    return kmask ? act + (static_cast<size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
  };
  const uint64_t wpol = l2_policy_evict_first();
  auto load = [&](int u, Frag& f) {
    const int e = uexp[u];
    const size_t row = static_cast<size_t>(e) * R + tile * TILE + g;
    load_w<K, 8>(f, w + row * CB, ws + row * SB, c, wpol);
  };

  Frag nxt;
  if (p < U) load(p, nxt);
  PDLWaitPrimary<PDL>();
  if (p < U) load_x(nxt, xrow(p), c);

  int stage = 0;
#pragma unroll 1
  for (int base = 0; base < U; base += DOWN_PAR) {
    const int st = kPartStages > 1 ? stage : 0;
    const Frag cur = nxt;
    const int u = base + p;
    if (u + DOWN_PAR < U) {
      load(u + DOWN_PAR, nxt);
      load_x(nxt, xrow(u + DOWN_PAR), c);
    }
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    if (u < U) mma_frag(cur, d);
#pragma unroll
    for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
      const int pp = threadIdx.x >> 5;
      const int uu = base + pp;
      const float wf = wfactor[uexp[uu]];
      const uint64_t um = umask[uu];
      float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
#pragma unroll
      for (int v = 0; v < 4; ++v) s[v] *= wf;
      const int n0 = 2 * t;
      const int n1 = 2 * t + 1;
      if (n0 < MaxM) {
        uint32_t km0 = uint32_t(um >> (8 * n0)) & 0xffu;
        while (km0) {
          const int k = __ffs(km0) - 1;
          km0 &= km0 - 1;
          ybuf[n0][k][g] = s[0];
          ybuf[n0][k][g + 8] = s[2];
        }
      }
      if (n1 < MaxM) {
        uint32_t km1 = uint32_t(um >> (8 * n1)) & 0xffu;
        while (km1) {
          const int k = __ffs(km1) - 1;
          km1 &= km1 - 1;
          ybuf[n1][k][g] = s[1];
          ybuf[n1][k][g + 8] = s[3];
        }
      }
    }
    stage ^= 1;
  }
  __syncthreads();

  if (threadIdx.x < TILE * M) {
    const int r = threadIdx.x & (TILE - 1);
    const int n = threadIdx.x / TILE;
    const int ch = tile * TILE + r;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int sl = n * TOPK + k;
      acc = fmaf(ld_dep_f32(wts + sl), ybuf[n][k][r], acc);
    }
    out[static_cast<size_t>(n) * R + ch] = __float2bfloat16_rn(acc);
  }
}

template <int H, int I, int TOPK, bool UpFirst, bool PDL>
struct Sm120QwNvfp4MoeDecode {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView g1_gate,
      const tvm::ffi::TensorView g1_up,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView g2,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView act_buf,
      tvm::ffi::TensorView out) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    if (M <= 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    constexpr int TILE = 16;
    constexpr int UP_WARPS = 4;
    constexpr int DOWN_WARPS = (I / 128) * 4;

    LaunchKernel(dim3(static_cast<unsigned>(I / 8), static_cast<unsigned>(M * TOPK)), UP_WARPS * 32, stream)
        .enable_pdl(PDL)(
            moe_up_decode_kernel<H, I, TOPK, UpFirst, PDL>,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const int*>(topk_ids.data_ptr()),
            static_cast<const uint8_t*>(w13.data_ptr()),
            static_cast<const uint8_t*>(s13.data_ptr()),
            static_cast<const float*>(g1_gate.data_ptr()),
            static_cast<const float*>(g1_up.data_ptr()),
            M,
            static_cast<__nv_bfloat16*>(act_buf.data_ptr()));

    if (M <= 4) {
      LaunchKernel(dim3(static_cast<unsigned>(H / TILE)), DOWN_WARPS * 32, stream).enable_pdl(PDL)(
          moe_down_decode_kernel<H, I, TOPK, 4, PDL>,
          static_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const uint8_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const float*>(g2.data_ptr()),
          M,
          static_cast<__nv_bfloat16*>(out.data_ptr()));
    } else {
      LaunchKernel(dim3(static_cast<unsigned>(H / TILE)), DOWN_WARPS * 32, stream).enable_pdl(PDL)(
          moe_down_decode_kernel<H, I, TOPK, 8, PDL>,
          static_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const uint8_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const float*>(g2.data_ptr()),
          M,
          static_cast<__nv_bfloat16*>(out.data_ptr()));
    }
  }
};

}  // namespace sm120_qw_nvfp4_moe_decode
}  // namespace sglang
