/***************************************************************************************************
 * Native SM120 Single-Kernel Intra-CTA K-Split FP8 W8A16 (MMA + SIMT) with L2::evict_first & PDL.
 *
 * Adapted for SGLang from qwengine:src/kernels/linear/fp8/{fp8_a16_ksplit_mma.cuh,fp8_simt.cuh}
 * (Apache-2.0, originally from cinference):
 *   - Eliminates cross-CTA split-K and separate sk_reduce_kernel launches completely by splitting
 *     K across warps INSIDE each CTA and reducing in shared memory.
 *   - Supports BOTH Per-Row FP8 (Block128=false) and Block-128x128 FP8 (Block128=true) with zero
 *     inner-loop overhead because every 64-col warp K-tile sits inside a single 128-col scale block.
 *   - Uses Blackwell CUDA 13.4+ cp.async.cg.shared.global.L2::cache_hint (L2::evict_first) and
 *     native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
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
namespace sm120_qw_fp8 {
using namespace device;

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template <int L2Policy>
__device__ __forceinline__ unsigned long long make_l2_policy() {
  unsigned long long pol = 0ull;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  if constexpr (L2Policy == 1) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  } else if constexpr (L2Policy == 2) {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  }
#endif
  return pol;
}

template <int L2Policy>
__device__ __forceinline__ void cp_async16_w(void* dst, const void* src, unsigned long long pol) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  if constexpr (L2Policy != 0) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_u32(dst)), "l"(src), "l"(pol));
    return;
  }
#endif
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async16_x(void* dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async16_x_full(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(
    float& c0, float& c1, float& c2, float& c3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned packed) {
  __nv_fp8x2_e4m3 fp8;
  fp8.__x = static_cast<uint16_t>(packed);
  const __half2 hp = static_cast<__half2>(fp8);
  const __nv_bfloat162 bp = __halves2bfloat162(__nv_bfloat16(__low2half(hp)),
                                             __nv_bfloat16(__high2half(hp)));
  return *reinterpret_cast<const unsigned*>(&bp);
}

__device__ __forceinline__ int swizzle_col64(int row, int col) {
  return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// ---------------------------------------------------------------------------
// 1. Single-Kernel Intra-CTA K-Split BF16-MMA FP8 W8A16 Kernel (ZERO sk_reduce)
// ---------------------------------------------------------------------------
template <bool Block128, int KWarps, int TileTokens, int Stages, int L2Policy>
__global__ __launch_bounds__(KWarps * 32, 2) void qw_fp8_ksplit_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_codes,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
  constexpr int kRowsPerCta = 16;
  constexpr int kTileK = 64;
  constexpr int kGroupK = KWarps * kTileK;  // 256 (KWarps=4) or 512 (KWarps=8)
  constexpr int kRowsPerWarp = kRowsPerCta / KWarps;
  constexpr int kTokenMmas = TileTokens / 8;

  union SharedStorage {
    struct {
      uint8_t codes[Stages][kRowsPerCta][kGroupK];
      __nv_bfloat16 acts[Stages][KWarps][TileTokens * kTileK];
    } st;
    float partial[KWarps * kTokenMmas * 32 * 4];
  };
  __shared__ __align__(16) SharedStorage smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int lid = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
  if (row0 >= N) return;

  const int k_groups = K / kGroupK;
  const int k_blocks = K >> 7;
  const int n_blk = row0 >> 7;
  const unsigned long long w_pol = make_l2_policy<L2Policy>();

  auto stage_codes = [&](int stage, int g_k0) {
    auto& cs = smem.st.codes[stage];
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
      const int r = warp * kRowsPerWarp + ri;
      const uint8_t* src_row = w_codes + static_cast<size_t>(row0 + r) * K + g_k0;
      for (int ch = lane; ch < kGroupK / 16; ch += 32) {
        const int swz = ch ^ (r & 7);
        cp_async16_w<L2Policy>(&cs[r][swz * 16], src_row + ch * 16, w_pol);
      }
    }
  };

  auto stage_acts = [&](int stage, int g_k0) {
    auto& xs = smem.st.acts[stage];
    constexpr int kItems = TileTokens * (kTileK / 8);
    const int k_base = g_k0 + warp * kTileK;
    for (int item = lane; item < kItems; item += 32) {
      const int tok = item >> 3;
      const int k8 = item & 7;
      __nv_bfloat16* dst = &xs[warp][tok * kTileK + swizzle_col64(tok, k8 * 8)];
      if (tok < M) {
        cp_async16_x_full(dst, x + static_cast<size_t>(tok) * K + k_base + k8 * 8);
      } else {
        cp_async16_x(dst, x + k_base + k8 * 8, 0);
      }
    }
  };

  const int b_row = lane & 7;
  const int b_k_off = ((lane >> 3) & 1) << 3;
  const int warp_k0 = warp * kTileK;
  float acc[kTokenMmas][4] = {};

  auto multiply_group = [&](int stage, int g_k0) {
    const auto& cs = smem.st.codes[stage];
    const auto& xs = smem.st.acts[stage];
    if constexpr (!Block128) {
#pragma unroll
      for (int ks = 0; ks < kTileK / 16; ++ks) {
        const int cc = ks * 16 + lid * 2;
        auto load_u16 = [&](int r, int c) -> unsigned {
          const int ch = (warp_k0 + c) >> 4;
          const int off = (ch ^ (r & 7)) * 16 + (c & 15);
          return static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(&cs[r][off]));
        };
        const unsigned a0 = e4m3x2_to_bf16x2(load_u16(gid, cc));
        const unsigned a1 = e4m3x2_to_bf16x2(load_u16(gid + 8, cc));
        const unsigned a2 = e4m3x2_to_bf16x2(load_u16(gid, cc + 8));
        const unsigned a3 = e4m3x2_to_bf16x2(load_u16(gid + 8, cc + 8));
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
          unsigned b0, b1;
          const int rr = tm * 8 + b_row;
          ldmatrix_x2(b0, b1, smem_u32(&xs[warp][rr * kTileK + swizzle_col64(rr, ks * 16 + b_k_off)]));
          mma_bf16(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], a0, a1, a2, a3, b0, b1);
        }
      }
    } else {
      // Every 64-col warp tile lies strictly inside ONE 128-col scale block!
      const int k_blk = (g_k0 + warp_k0) >> 7;
      const float blk_s = scales[n_blk * k_blocks + k_blk];
      float gacc[kTokenMmas][4] = {};
#pragma unroll
      for (int ks = 0; ks < kTileK / 16; ++ks) {
        const int cc = ks * 16 + lid * 2;
        auto load_u16 = [&](int r, int c) -> unsigned {
          const int ch = (warp_k0 + c) >> 4;
          const int off = (ch ^ (r & 7)) * 16 + (c & 15);
          return static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(&cs[r][off]));
        };
        const unsigned a0 = e4m3x2_to_bf16x2(load_u16(gid, cc));
        const unsigned a1 = e4m3x2_to_bf16x2(load_u16(gid + 8, cc));
        const unsigned a2 = e4m3x2_to_bf16x2(load_u16(gid, cc + 8));
        const unsigned a3 = e4m3x2_to_bf16x2(load_u16(gid + 8, cc + 8));
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
          unsigned b0, b1;
          const int rr = tm * 8 + b_row;
          ldmatrix_x2(b0, b1, smem_u32(&xs[warp][rr * kTileK + swizzle_col64(rr, ks * 16 + b_k_off)]));
          mma_bf16(gacc[tm][0], gacc[tm][1], gacc[tm][2], gacc[tm][3], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int tm = 0; tm < kTokenMmas; ++tm) {
        acc[tm][0] = fmaf(gacc[tm][0], blk_s, acc[tm][0]);
        acc[tm][1] = fmaf(gacc[tm][1], blk_s, acc[tm][1]);
        acc[tm][2] = fmaf(gacc[tm][2], blk_s, acc[tm][2]);
        acc[tm][3] = fmaf(gacc[tm][3], blk_s, acc[tm][3]);
      }
    }
  };

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  if constexpr (Stages == 1) {
    stage_codes(0, 0);
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
    stage_acts(0, 0);
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    for (int gi = 0; gi < k_groups; ++gi) {
      multiply_group(0, gi * kGroupK);
      if (gi + 1 < k_groups) {
        __syncthreads();
        const int nk = (gi + 1) * kGroupK;
        stage_codes(0, nk);
        stage_acts(0, nk);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
      }
    }
  } else {
    stage_codes(0, 0);
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
    stage_acts(0, 0);
    asm volatile("cp.async.commit_group;\n");
    for (int gi = 0; gi < k_groups; ++gi) {
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      const int nxt = gi + 1;
      if (nxt < k_groups) {
        stage_codes(nxt & 1, nxt * kGroupK);
        stage_acts(nxt & 1, nxt * kGroupK);
      }
      asm volatile("cp.async.commit_group;\n");
      multiply_group(gi & 1, gi * kGroupK);
    }
  }

  __syncthreads();
  float* partial = smem.partial;
  if ((warp & 1) != 0) {
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) {
      *reinterpret_cast<float4*>(partial + ((warp * kTokenMmas + tm) * 32 + lane) * 4) =
          make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
    }
  }
  __syncthreads();
  if ((warp & 1) == 0) {
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) {
      const float4 p =
          *reinterpret_cast<const float4*>(partial + (((warp + 1) * kTokenMmas + tm) * 32 + lane) * 4);
      acc[tm][0] += p.x;
      acc[tm][1] += p.y;
      acc[tm][2] += p.z;
      acc[tm][3] += p.w;
      if (warp != 0) {
        *reinterpret_cast<float4*>(partial + ((warp * kTokenMmas + tm) * 32 + lane) * 4) =
            make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float top_s = 1.0f;
    float bot_s = 1.0f;
    if constexpr (!Block128) {
      float ls = (lid < 2) ? scales[row0 + gid + lid * 8] : 0.0f;
      top_s = __shfl_sync(0xffffffffu, ls, lane & ~3);
      bot_s = __shfl_sync(0xffffffffu, ls, (lane & ~3) + 1);
    }
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) {
      float4 s = make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
#pragma unroll
      for (int sp = 2; sp < KWarps; sp += 2) {
        const float4 v =
            *reinterpret_cast<const float4*>(partial + ((sp * kTokenMmas + tm) * 32 + lane) * 4);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
      const int tok0 = tm * 8 + 2 * lid;
      if (tok0 < M) {
        out[static_cast<size_t>(tok0) * N + row0 + gid] = __float2bfloat16_rn(s.x * top_s);
        out[static_cast<size_t>(tok0) * N + row0 + gid + 8] = __float2bfloat16_rn(s.z * bot_s);
      }
      if (tok0 + 1 < M) {
        out[static_cast<size_t>(tok0 + 1) * N + row0 + gid] = __float2bfloat16_rn(s.y * top_s);
        out[static_cast<size_t>(tok0 + 1) * N + row0 + gid + 8] = __float2bfloat16_rn(s.w * bot_s);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Pure-Register SIMT FP8 W8A16 Kernel for Small/Wide Decode Shapes (M<=8)
//    (e.g. N=1024 K=2048, N=2048 K=512, N=12288 K=2048, N=9216 K=2048)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum4(float v0, float v1, float v2, float v3, int lane) {
  const float a0 = __shfl_xor_sync(0xffffffffu, (lane & 8) ? v0 : v1, 8);
  const float b0 = ((lane & 8) ? v1 : v0) + a0;
  const float a1 = __shfl_xor_sync(0xffffffffu, (lane & 8) ? v2 : v3, 8);
  const float b1 = ((lane & 8) ? v3 : v2) + a1;
  const float c = __shfl_xor_sync(0xffffffffu, (lane & 16) ? b0 : b1, 16);
  float s = ((lane & 16) ? b1 : b0) + c;
  s += __shfl_xor_sync(0xffffffffu, s, 4);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  return s;
}

template <int L2Policy>
__device__ __forceinline__ uint4 ld_w16(const void* p, unsigned long long pol) {
  uint4 v;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  if constexpr (L2Policy != 0) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
  }
#endif
  asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <bool Block128, int RowWarps, int RowsPerWarp, int KSplit, int L2Policy>
__global__ __launch_bounds__(RowWarps * KSplit * 32, 4) void qw_fp8_simt8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_codes,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
  constexpr int kWarps = RowWarps * KSplit;
  constexpr int kRowsPerCta = RowWarps * RowsPerWarp;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rw = warp % RowWarps;
  const int ks = warp / RowWarps;
  const int row_base = static_cast<int>(blockIdx.x) * kRowsPerCta + rw * RowsPerWarp;
  if (row_base >= N) return;

  const int k_blocks = K >> 7;
  const int slice_k = K / KSplit;
  const int k_begin = ks * slice_k;
  const int k_end = k_begin + slice_k;
  const unsigned long long pol = make_l2_policy<L2Policy>();

  // 16 FP8 bytes per lane per step = 512 cols per warp step (for K>=512)
  // For K==512 & KSplit==1: exactly 1 step!
  float acc[RowsPerWarp][8] = {};

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif

  // Prefetch first weight step before PDL wait
  uint4 wq[RowsPerWarp];
  int col = k_begin + lane * 16;
  if (col < k_end) {
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
      wq[r] = ld_w16<L2Policy>(w_codes + static_cast<size_t>(row_base + r) * K + col, pol);
    }
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  while (col < k_end) {
    float xf[8][16];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < M) {
        const __nv_bfloat16* xp = x + static_cast<size_t>(t) * K + col;
        const uint4 v0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 v1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f0 = __bfloat1622float2(b0[j]);
          float2 f1 = __bfloat1622float2(b1[j]);
          xf[t][2 * j] = f0.x;
          xf[t][2 * j + 1] = f0.y;
          xf[t][8 + 2 * j] = f1.x;
          xf[t][8 + 2 * j + 1] = f1.y;
        }
      }
    }

    const int k_blk = col >> 7;
    const int n_blk = row_base >> 7;
    const float blk_s = Block128 ? scales[n_blk * k_blocks + k_blk] : 1.0f;

#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
      const uint32_t words[4] = {wq[r].x, wq[r].y, wq[r].z, wq[r].w};
      float wf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        wf[4 * i + 0] = a.x * blk_s;
        wf[4 * i + 1] = a.y * blk_s;
        wf[4 * i + 2] = b.x * blk_s;
        wf[4 * i + 3] = b.y * blk_s;
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < M) {
          float a = acc[r][t];
#pragma unroll
          for (int j = 0; j < 16; ++j) a = fmaf(wf[j], xf[t][j], a);
          acc[r][t] = a;
        }
      }
    }

    col += 512;
    if (col < k_end) {
#pragma unroll
      for (int r = 0; r < RowsPerWarp; ++r) {
        wq[r] = ld_w16<L2Policy>(w_codes + static_cast<size_t>(row_base + r) * K + col, pol);
      }
    }
  }

  __shared__ float kbuf[KSplit > 1 ? KSplit : 1][RowWarps][RowsPerWarp][8];

  // Reduce across lanes
  float res[RowsPerWarp][8];
#pragma unroll
  for (int r = 0; r < RowsPerWarp; ++r) {
    const float s0 = warp_sum4(acc[r][0], acc[r][1], acc[r][2], acc[r][3], lane);
    const float s1 = warp_sum4(acc[r][4], acc[r][5], acc[r][6], acc[r][7], lane);
    if constexpr (KSplit > 1) {
      if ((lane & 7) == 0) {
        const int g = lane >> 3;
        kbuf[ks][rw][r][g] = s0;
        kbuf[ks][rw][r][4 + g] = s1;
      }
    } else {
      const float sc = Block128 ? 1.0f : scales[row_base + r];
      if ((lane & 7) == 0) {
        const int g = lane >> 3;
        if (g < M) out[static_cast<size_t>(g) * N + row_base + r] = __float2bfloat16_rn(s0 * sc);
        if (4 + g < M) out[static_cast<size_t>(4 + g) * N + row_base + r] = __float2bfloat16_rn(s1 * sc);
      }
    }
  }

  if constexpr (KSplit > 1) {
    __syncthreads();
    if (ks == 0) {
      for (int idx = lane; idx < RowsPerWarp * M; idx += 32) {
        const int r = idx / M;
        const int t = idx % M;
        float tot = 0.0f;
#pragma unroll
        for (int s = 0; s < KSplit; ++s) tot += kbuf[s][rw][r][t];
        const float sc = Block128 ? 1.0f : scales[row_base + r];
        out[static_cast<size_t>(t) * N + row_base + r] = __float2bfloat16_rn(tot * sc);
      }
    }
  }
}

template <bool Block128, int KWarps, int TileTokens, int Stages, int L2Policy>
struct Sm120QwFp8KSplit {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView sc,
      tvm::ffi::TensorView out) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    if (M <= 0 || N <= 0) return;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    LaunchKernel(dim3(N / 16), KWarps * 32, stream)
        .enable_pdl(true)(
            qw_fp8_ksplit_mma_kernel<Block128, KWarps, TileTokens, Stages, L2Policy>,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const uint8_t*>(w.data_ptr()),
            static_cast<const float*>(sc.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            M, N, K);
  }
};

template <bool Block128, int RowWarps, int RowsPerWarp, int KSplit, int L2Policy>
struct Sm120QwFp8Simt8 {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView sc,
      tvm::ffi::TensorView out) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    if (M <= 0 || N <= 0) return;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    LaunchKernel(dim3(N / (RowWarps * RowsPerWarp)), RowWarps * KSplit * 32, stream)
        .enable_pdl(true)(
            qw_fp8_simt8_kernel<Block128, RowWarps, RowsPerWarp, KSplit, L2Policy>,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const uint8_t*>(w.data_ptr()),
            static_cast<const float*>(sc.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            M, N, K);
  }
};

}  // namespace sm120_qw_fp8
}  // namespace sglang
