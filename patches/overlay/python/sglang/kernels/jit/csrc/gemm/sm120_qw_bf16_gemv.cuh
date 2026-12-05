/***************************************************************************************************
 * Native SM120 Single-Kernel Intra-CTA K-Split BF16 GEMV (ZERO sk_reduce_kernel!).
 *
 * Adapted for SGLang from qwengine:src/kernels/linear/bf16/bf16_gemv.cuh (Apache-2.0):
 *   - Replaces split-K + separate sk_reduce_kernel for Qwen4 small-N BF16 projections:
 *       GDN in_proj_ba [64, 2048] (x30), MoE router gate [256, 2048] (x40),
 *       QSA indexer [640, 2048] (x10), shared_expert gate_up [1024, 2048] (x40 on FP8).
 *   - 100% lossless BF16 with FP32 accumulation and deterministic fixed-order K-split reduction.
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace sm120_qw_bf16 {
using namespace device;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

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

__device__ __forceinline__ uint4 ld_bf16_cg(const __nv_bfloat16* p) {
  uint4 v;
  asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <int MaxM, int RowsPerWarp, int RowWarps, int KSplit>
__global__ __launch_bounds__(RowWarps * KSplit * 32, 4) void qw_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rw = warp % RowWarps;
  const int ks = warp / RowWarps;
  const int row0 = (static_cast<int>(blockIdx.x) * RowWarps + rw) * RowsPerWarp;
  if (row0 >= N) return;

  const int slice_k = K / KSplit;
  const int k_begin = ks * slice_k;
  const int k_end = k_begin + slice_k;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif

  uint4 wp[RowsPerWarp];
  int kk = k_begin + lane * 8;
  if (kk < k_end) {
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
      wp[r] = (row0 + r < N) ? ld_bf16_cg(w + static_cast<size_t>(row0 + r) * K + kk)
                             : make_uint4(0, 0, 0, 0);
    }
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  float acc[RowsPerWarp][MaxM] = {};
  while (kk < k_end) {
    float wf[RowsPerWarp][8];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&wp[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(b[j]);
        wf[r][2 * j] = f.x;
        wf[r][2 * j + 1] = f.y;
      }
    }
#pragma unroll
    for (int t = 0; t < MaxM; ++t) {
      if (t < M) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * K + kk);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float xf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(xb[j]);
          xf[2 * j] = f.x;
          xf[2 * j + 1] = f.y;
        }
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
          float a = acc[r][t];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[r][j], xf[j], a);
          acc[r][t] = a;
        }
      }
    }
    kk += 256;
    if (kk < k_end) {
#pragma unroll
      for (int r = 0; r < RowsPerWarp; ++r) {
        wp[r] = (row0 + r < N) ? ld_bf16_cg(w + static_cast<size_t>(row0 + r) * K + kk)
                               : make_uint4(0, 0, 0, 0);
      }
    }
  }

  __shared__ float smem[KSplit > 1 ? KSplit : 1][RowWarps][RowsPerWarp][MaxM];

#pragma unroll
  for (int r = 0; r < RowsPerWarp; ++r) {
    if constexpr (MaxM == 8) {
      const float s0 = warp_sum4(acc[r][0], acc[r][1], acc[r][2], acc[r][3], lane);
      const float s1 = warp_sum4(acc[r][4], acc[r][5], acc[r][6], acc[r][7], lane);
      if constexpr (KSplit > 1) {
        if ((lane & 7) == 0) {
          const int g = lane >> 3;
          smem[ks][rw][r][g] = s0;
          smem[ks][rw][r][4 + g] = s1;
        }
      } else if (row0 + r < N && (lane & 7) == 0) {
        const int g = lane >> 3;
        if (g < M) out[static_cast<size_t>(g) * N + row0 + r] = __float2bfloat16_rn(s0);
        if (4 + g < M) out[static_cast<size_t>(4 + g) * N + row0 + r] = __float2bfloat16_rn(s1);
      }
    } else {
#pragma unroll
      for (int t = 0; t < MaxM; ++t) {
        if (t < M) {
          const float s = warp_sum(acc[r][t]);
          if (lane == 0) {
            if constexpr (KSplit > 1) {
              smem[ks][rw][r][t] = s;
            } else if (row0 + r < N) {
              out[static_cast<size_t>(t) * N + row0 + r] = __float2bfloat16_rn(s);
            }
          }
        }
      }
    }
  }

  if constexpr (KSplit > 1) {
    __syncthreads();
    if (ks == 0) {
      for (int idx = lane; idx < RowsPerWarp * M; idx += 32) {
        const int r = idx / M;
        const int t = idx % M;
        if (row0 + r < N) {
          float tot = 0.0f;
#pragma unroll
          for (int s = 0; s < KSplit; ++s) tot += smem[s][rw][r][t];
          out[static_cast<size_t>(t) * N + row0 + r] = __float2bfloat16_rn(tot);
        }
      }
    }
  }
}

template <int MaxM, int RowsPerWarp, int RowWarps, int KSplit>
struct Sm120QwBf16Gemv {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      tvm::ffi::TensorView out) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    if (M <= 0 || N <= 0) return;
    const int rows_per_cta = RowWarps * RowsPerWarp;
    const int blocks = (N + rows_per_cta - 1) / rows_per_cta;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    LaunchKernel(dim3(blocks), RowWarps * KSplit * 32, stream)
        .enable_pdl(true)(
            qw_bf16_gemv_kernel<MaxM, RowsPerWarp, RowWarps, KSplit>,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const __nv_bfloat16*>(w.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            M, N, K);
  }
};

}  // namespace sm120_qw_bf16
}  // namespace sglang
