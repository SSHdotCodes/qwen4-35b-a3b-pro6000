/***************************************************************************************************
 * Native SM120 Blackwell Cluster-DSMEM Fused Hyper-Connection Mix (BF16 lossless + FP8 W8A16)
 * for 1 <= M <= 16, HC = 4, H = 2048, R = 256.
 *
 * Adapted for SGLang from qwengine:src/kernels/gr/gr.cu and fp8_gemv.cuh (Apache-2.0):
 *   1) hc_down_cluster_kernel (__cluster_dims__(4, 1, 1)):
 *      - 1 CTA per HC stream (s = 0..3), reducing all 4 streams via Blackwell Distributed Shared
 *        Memory (cluster.map_shared_rank + barrier.cluster) — ZERO global atomics, ZERO global
 *        partial buffer, ZERO spin-wait barriers!
 *      - Single-pass K = 2048 (256 threads x 8 elems/thread), triggers PDL early so hc_up
 *        overlaps W_up weight prefetch with hc_down execution.
 *   2) hc_up_mix_kernel (PDL-chained, zero SMEM, zero __syncthreads()):
 *      - 2 warps/CTA x 1024 CTAs = 2048 output channels; 1 warp owns all 4 streams of channel j
 *        with single-pass K = 256 (32 lanes x 8 elems/lane, 100% coalesced 256B/512B loads).
 *      - Prefetches W_up before pdl_wait(), reduces all 4 streams via warp_sum4 butterfly,
 *        computes 0.25 * sum_s(sigmoid(gate_s) * X[t, s*H + j]) directly into Out[t, j].
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace sm120_qw_hc_mix {
using namespace device;
namespace cg = cooperative_groups;

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;  // 8192
constexpr int kDownRows = 256;
constexpr int kDownThreads = 256;           // 8 warps, 8 elements/thread -> 2048 = 1 pass!
constexpr int kDownWarps = kDownThreads / 32;

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* pointer) {
  asm("" : "+l"(pointer));
  return pointer;
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t bits) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}

__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[8]) {
  __nv_fp8x2_e4m3 p0, p1, p2, p3;
  p0.__x = static_cast<__nv_fp8x2_storage_t>(q.x & 0xffffu);
  p1.__x = static_cast<__nv_fp8x2_storage_t>(q.x >> 16);
  p2.__x = static_cast<__nv_fp8x2_storage_t>(q.y & 0xffffu);
  p3.__x = static_cast<__nv_fp8x2_storage_t>(q.y >> 16);
  const float2 a = static_cast<float2>(p0);
  const float2 b = static_cast<float2>(p1);
  const float2 c = static_cast<float2>(p2);
  const float2 d = static_cast<float2>(p3);
  w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
  w[4] = c.x; w[5] = c.y; w[6] = d.x; w[7] = d.y;
}

__device__ __forceinline__ void decode_bf16x8(uint4 q, float (&w)[8]) {
  const float2 a = bf16x2_to_f2(q.x);
  const float2 b = bf16x2_to_f2(q.y);
  const float2 c = bf16x2_to_f2(q.z);
  const float2 d = bf16x2_to_f2(q.w);
  w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
  w[4] = c.x; w[5] = c.y; w[6] = d.x; w[7] = d.y;
}

__device__ __forceinline__ float dot8_bf16(const float (&w)[8], uint4 x) {
  const float2 x0 = bf16x2_to_f2(x.x);
  const float2 x1 = bf16x2_to_f2(x.y);
  const float2 x2 = bf16x2_to_f2(x.z);
  const float2 x3 = bf16x2_to_f2(x.w);
  float s = w[0] * x0.x;
  s = fmaf(w[1], x0.y, s);
  s = fmaf(w[2], x1.x, s);
  s = fmaf(w[3], x1.y, s);
  s = fmaf(w[4], x2.x, s);
  s = fmaf(w[5], x2.y, s);
  s = fmaf(w[6], x3.x, s);
  s = fmaf(w[7], x3.y, s);
  return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Reduces 4 independent values across a warp in 5 shuffles:
// lane 0 holds sum(v0), lane 8 holds sum(v1), lane 16 holds sum(v2), lane 24 holds sum(v3).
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

__device__ __forceinline__ float fast_silu(float v) {
  return v / (1.0f + __expf(-v));
}

__device__ __forceinline__ float fast_sigmoid(float v) {
  return 1.0f / (1.0f + __expf(-v));
}

// =================================================================================================
// KERNEL 1: Cluster-DSMEM hc_down (4 CTAs/cluster = 1 CTA per stream s=0..3)
// =================================================================================================
template <bool IsFp8, int Chunk, int FuseRows, bool PDL>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(kDownThreads)
void hc_down_cluster_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W_down,
    const float* __restrict__ S_down,
    __nv_bfloat16* __restrict__ R_out,
    int tokens) {
  static_assert(kDownRows % FuseRows == 0);
  static_assert(Chunk >= 1 && Chunk <= 8);

  const auto cluster = cg::this_cluster();
  const int group = static_cast<int>(blockIdx.x) >> 2;
  const int s = static_cast<int>(blockIdx.x) & 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k0 = tid * 8;
  const int col_base = s * kHidden + k0;

  // Trigger hc_up early so its W_up prefetch overlaps with hc_down!
  PDLTriggerSecondary<PDL>();

  // Prefetch FuseRows of W_down BEFORE pdl_wait()!
  uint2 wq[IsFp8 ? FuseRows : 1];
  uint4 wb[IsFp8 ? 1 : FuseRows];
  if constexpr (IsFp8) {
    const uint8_t* wc = static_cast<const uint8_t*>(W_down);
#pragma unroll
    for (int j = 0; j < FuseRows; ++j) {
      const int row = group * FuseRows + j;
      wq[j] = ld_cg_u2(wc + static_cast<size_t>(row) * kWidth + col_base);
    }
  } else {
    const __nv_bfloat16* wc = static_cast<const __nv_bfloat16*>(W_down);
#pragma unroll
    for (int j = 0; j < FuseRows; ++j) {
      const int row = group * FuseRows + j;
      wb[j] = ld_cg_u4(wc + static_cast<size_t>(row) * kWidth + col_base);
    }
  }

  float row_scale = 1.0f;
  if constexpr (IsFp8) {
    if (s == 0 && tid < FuseRows) {
      row_scale = S_down[group * FuseRows + tid];
    }
  }

  __shared__ float s_part[kDownWarps][FuseRows][Chunk];
  __shared__ float s_cta[kStreams][FuseRows][16];
  __shared__ float s_scales[IsFp8 ? FuseRows : 1];
  if constexpr (IsFp8) {
    if (s == 0 && tid < FuseRows) s_scales[tid] = row_scale;
  }

  // Signal cluster arrival before pdl_wait() so peer CTAs can overlap.
  asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");

  PDLWaitPrimary<PDL>();
  const __nv_bfloat16* X_coh = pdl_coherent(X);

  bool cluster_waited = false;
  for (int t0 = 0; t0 < tokens; t0 += Chunk) {
    const int nt = min(Chunk, tokens - t0);
    uint4 xb[Chunk];
#pragma unroll
    for (int u = 0; u < Chunk; ++u) {
      if (u < nt) {
        xb[u] = *reinterpret_cast<const uint4*>(
            X_coh + static_cast<size_t>(t0 + u) * kWidth + col_base);
      } else {
        xb[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }

#pragma unroll
    for (int j = 0; j < FuseRows; ++j) {
      float w[8];
      if constexpr (IsFp8) {
        decode_e4m3x8(wq[j], w);
      } else {
        decode_bf16x8(wb[j], w);
      }
      float a[Chunk];
#pragma unroll
      for (int u = 0; u < Chunk; ++u) {
        a[u] = dot8_bf16(w, xb[u]);
      }
      if constexpr (Chunk >= 3) {
        const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
        if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4)) {
          s_part[warp][j][lane >> 3] = s4;
        }
        if constexpr (Chunk == 5) {
          const float s5 = warp_sum(a[4]);
          if (lane == 0) s_part[warp][j][4] = s5;
        } else if constexpr (Chunk >= 6) {
          const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f, Chunk >= 8 ? a[7] : 0.f, lane);
          if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk) {
            s_part[warp][j][4 + (lane >> 3)] = s8;
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
        if (lane == 0) {
#pragma unroll
          for (int u = 0; u < Chunk; ++u) s_part[warp][j][u] = a[u];
        }
      }
    }

    __syncthreads();
    if (!cluster_waited) {
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      cluster_waited = true;
    }
    if (tid < FuseRows * Chunk) {
      const int j = tid / Chunk;
      const int u = tid % Chunk;
      if (u < nt) {
        float v = 0.f;
#pragma unroll
        for (int ww = 0; ww < kDownWarps; ++ww) v += s_part[ww][j][u];
        *cluster.map_shared_rank(&s_cta[s][j][t0 + u], 0) = v;
      }
    }
    if (t0 + Chunk < tokens) __syncthreads();
  }

  cluster.sync();
  if (s != 0) return;

  for (int i = tid; i < FuseRows * tokens; i += kDownThreads) {
    const int j = i / tokens;
    const int t = i % tokens;
    float v = s_cta[0][j][t] + s_cta[1][j][t] + s_cta[2][j][t] + s_cta[3][j][t];
    if constexpr (IsFp8) {
      v *= s_scales[j];
    }
    const int row = group * FuseRows + j;
    R_out[static_cast<size_t>(t) * kDownRows + row] = __float2bfloat16_rn(fast_silu(v * 0.25f));
  }
}

// =================================================================================================
// KERNEL 2: PDL-chained hc_up_mix (zero SMEM, zero __syncthreads(), 1024 CTAs x 2 warps)
// =================================================================================================
template <bool IsFp8, int Chunk, bool PDL>
__global__ __launch_bounds__(64, 8)
void hc_up_mix_kernel(
    const __nv_bfloat16* __restrict__ R_in,
    const void* __restrict__ W_up,
    const float* __restrict__ S_up,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Out,
    int tokens) {
  static_assert(Chunk >= 1 && Chunk <= 8);

  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..1
  const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31 -> cols lane*8 .. lane*8+7
  const int j = static_cast<int>(blockIdx.x) * 2 + warp;
  if (j >= kHidden) return;
  const int col = lane * 8;

  // Prefetch all 4 streams of W_up[s*H + j, col..col+7] BEFORE pdl_wait()!
  uint2 wq[IsFp8 ? kStreams : 1];
  uint4 wb[IsFp8 ? 1 : kStreams];
  if constexpr (IsFp8) {
    const uint8_t* wc = static_cast<const uint8_t*>(W_up);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const size_t row = static_cast<size_t>(s) * kHidden + j;
      wq[s] = ld_cg_u2(wc + row * kDownRows + col);
    }
  } else {
    const __nv_bfloat16* wc = static_cast<const __nv_bfloat16*>(W_up);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const size_t row = static_cast<size_t>(s) * kHidden + j;
      wb[s] = ld_cg_u4(wc + row * kDownRows + col);
    }
  }

  const int my_s = lane >> 3;  // 0..3 for lanes 0,8,16,24
  float my_scale = 1.0f;
  if constexpr (IsFp8) {
    if ((lane & 7) == 0) {
      my_scale = S_up[my_s * kHidden + j];
    }
  }

  PDLWaitPrimary<PDL>();
  const __nv_bfloat16* R_coh = pdl_coherent(R_in);
  const __nv_bfloat16* X_coh = pdl_coherent(X);

  for (int t0 = 0; t0 < tokens; t0 += Chunk) {
    const int nt = min(Chunk, tokens - t0);
    uint4 rb[Chunk];
#pragma unroll
    for (int u = 0; u < Chunk; ++u) {
      if (u < nt) {
        rb[u] = *reinterpret_cast<const uint4*>(
            R_coh + static_cast<size_t>(t0 + u) * kDownRows + col);
      } else {
        rb[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    float acc[kStreams][Chunk];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float w[8];
      if constexpr (IsFp8) {
        decode_e4m3x8(wq[s], w);
      } else {
        decode_bf16x8(wb[s], w);
      }
#pragma unroll
      for (int u = 0; u < Chunk; ++u) {
        acc[s][u] = dot8_bf16(w, rb[u]);
      }
    }

#pragma unroll
    for (int u = 0; u < Chunk; ++u) {
      if (u >= nt) break;
      const int t = t0 + u;
      const float sum4 = warp_sum4(acc[0][u], acc[1][u], acc[2][u], acc[3][u], lane);
      float prod = 0.0f;
      if ((lane & 7) == 0) {
        const float xval = __bfloat162float(
            X_coh[static_cast<size_t>(t) * kWidth + static_cast<size_t>(my_s) * kHidden + j]);
        const float gate = fast_sigmoid(sum4 * my_scale);
        prod = gate * xval;
      }
      const float p1 = __shfl_down_sync(0xffffffffu, prod, 8);
      const float p2 = __shfl_down_sync(0xffffffffu, prod, 16);
      const float p3 = __shfl_down_sync(0xffffffffu, prod, 24);
      if (lane == 0) {
        Out[static_cast<size_t>(t) * kHidden + j] =
            __float2bfloat16_rn((prod + p1 + p2 + p3) * 0.25f);
      }
    }
  }
}

template <bool IsFp8, bool PDL>
struct Sm120QwHcMix {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView s_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView s_up,
      tvm::ffi::TensorView r_buf,
      tvm::ffi::TensorView out) {
    using namespace host;
    const int tokens = static_cast<int>(x.size(0));
    if (tokens <= 0) return;

    const DLDevice device = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
    const void* wd_ptr = w_down.data_ptr();
    const auto* sd_ptr = static_cast<const float*>(s_down.data_ptr());
    const void* wu_ptr = w_up.data_ptr();
    const auto* su_ptr = static_cast<const float*>(s_up.data_ptr());
    auto* r_ptr = static_cast<__nv_bfloat16*>(r_buf.data_ptr());
    auto* o_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());

    auto launch_pair = [&](auto chunk_tag, auto fuse_tag) {
      constexpr int C = decltype(chunk_tag)::value;
      constexpr int FR = decltype(fuse_tag)::value;
      constexpr unsigned kDownGrid = static_cast<unsigned>((kDownRows / FR) * kStreams);
      constexpr unsigned kUpGrid = static_cast<unsigned>(kHidden / 2);

      LaunchKernel(dim3(kDownGrid), kDownThreads, stream).enable_pdl(PDL)(
          hc_down_cluster_kernel<IsFp8, C, FR, PDL>, x_ptr, wd_ptr, sd_ptr, r_ptr, tokens);
      LaunchKernel(dim3(kUpGrid), 64, stream).enable_pdl(PDL)(
          hc_up_mix_kernel<IsFp8, C, PDL>, r_ptr, wu_ptr, su_ptr, x_ptr, o_ptr, tokens);
    };

    if (tokens == 1) {
      launch_pair(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else if (tokens == 2) {
      launch_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    } else if (tokens <= 4) {
      launch_pair(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
    } else {
      launch_pair(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
    }
  }
};

}  // namespace sm120_qw_hc_mix
}  // namespace sglang
