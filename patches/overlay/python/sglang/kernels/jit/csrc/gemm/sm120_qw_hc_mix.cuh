/***************************************************************************************************
 * Native SM120 Blackwell Cluster-DSMEM Fused Hyper-Connection Mix (M <= 8, H=2048, HC=4, R=256).
 *
 * Adapted for SGLang from qwengine:src/kernels/gr/gr.cu (Apache-2.0):
 *   - Uses __cluster_dims__(4, 1, 1): each of the 4 CTAs in a cluster owns one HC stream
 *     (2048 elements = 8 warps * 32 lanes * 8 elements/lane), reduces via DSMEM into rank 0
 *     (mapa.shared::cluster.u32 + barrier.cluster.arrive/wait) with ZERO global barriers.
 *   - Uses packed uint4 xb[8] (32 regs for M=8 instead of 64) + FuseRows=8 + warp_sum4 so M=8
 *     runs at full occupancy with ZERO register spills!
 *   - Supports both per-channel FP8 (IsFp8=true) and 100% lossless BF16 (IsFp8=false).
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace sm120_qw_hc_mix {
using namespace device;

constexpr int kHcHidden = 2048;
constexpr int kHcStreams = 4;
constexpr int kHcWidth = kHcHidden * kHcStreams;  // 8192
constexpr int kHcRank = 256;
constexpr int kDownWarps = 8;
constexpr int kDownThreads = kDownWarps * 32;  // 256
constexpr int kFuseRows = 8;                   // 32 clusters * 4 CTAs = 128 CTAs (1 wave!)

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

__device__ __forceinline__ uint64_t hc_evict_first_pol() {
  uint64_t pol = 0ull;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
  return pol;
}

__device__ __forceinline__ uint2 ld_u64_cg(const void* p) {
  uint2 v;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  const uint64_t pol = hc_evict_first_pol();
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.cg.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_u128_cg(const void* p) {
  uint4 v;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
  const uint64_t pol = hc_evict_first_pol();
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[8]) {
  const uint32_t words[2] = {q.x, q.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    __nv_fp8x2_e4m3 lo, hi;
    lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
    hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
    const float2 a = static_cast<float2>(lo);
    const float2 b = static_cast<float2>(hi);
    w[4 * i + 0] = a.x;
    w[4 * i + 1] = a.y;
    w[4 * i + 2] = b.x;
    w[4 * i + 3] = b.y;
  }
}

__device__ __forceinline__ void decode_bf16x8(uint4 q, float (&w)[8]) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b[i]);
    w[2 * i] = f.x;
    w[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ float dot8_packed_bf16(const float (&w)[8], const uint4& xb) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xb);
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b[i]);
    a = fmaf(w[2 * i], f.x, a);
    a = fmaf(w[2 * i + 1], f.y, a);
  }
  return a;
}

__device__ __forceinline__ uint32_t cluster_rank_x() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void st_shared_rank0(float* local_ptr, float val) {
  uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(local_ptr));
  uint32_t remote_addr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote_addr) : "r"(local_addr));
  asm volatile("st.shared::cluster.f32 [%0], %1;" : : "r"(remote_addr), "f"(val) : "memory");
}

// ---------------------------------------------------------------------------
// Kernel 1: 4-CTA Cluster-DSMEM Down Projection [M, 8192] @ [256, 8192]^T -> silu(v * 0.25)
// ---------------------------------------------------------------------------
template <bool IsFp8, bool EnablePdl, int MaxM>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(kDownThreads, 2)
qw_hc_down_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_down,
    const float* __restrict__ s_down,
    __nv_bfloat16* __restrict__ r_out,
    int M) {
  const int s = static_cast<int>(cluster_rank_x());
  const int group = static_cast<int>(blockIdx.x) >> 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = warp * 256 + lane * 8;
  const int k0 = s * kHcHidden + d0;

  __shared__ float s_part[kDownWarps][kFuseRows][MaxM];
  __shared__ float s_cta[4][kFuseRows][MaxM];

  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // Preload weights before PDL wait
  uint2 wq_fp8[kFuseRows];
  uint4 wq_bf16[kFuseRows];
  if constexpr (IsFp8) {
    const auto* wp = static_cast<const uint8_t*>(w_down);
#pragma unroll
    for (int j = 0; j < kFuseRows; ++j) {
      wq_fp8[j] = ld_u64_cg(wp + static_cast<size_t>(group * kFuseRows + j) * kHcWidth + k0);
    }
  } else {
    const auto* wp = static_cast<const __nv_bfloat16*>(w_down);
#pragma unroll
    for (int j = 0; j < kFuseRows; ++j) {
      wq_bf16[j] = ld_u128_cg(wp + static_cast<size_t>(group * kFuseRows + j) * kHcWidth + k0);
    }
  }

  if constexpr (EnablePdl) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
  }

  // Keep M <= 8 tokens packed as uint4 xb[MaxM] (32 regs for M=8!)
  uint4 xb[MaxM];
#pragma unroll
  for (int t = 0; t < MaxM; ++t) {
    xb[t] = (t < M) ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * kHcWidth + k0)
                    : make_uint4(0, 0, 0, 0);
  }

#pragma unroll
  for (int j = 0; j < kFuseRows; ++j) {
    float w[8];
    if constexpr (IsFp8) {
      decode_e4m3x8(wq_fp8[j], w);
    } else {
      decode_bf16x8(wq_bf16[j], w);
    }
    float a[MaxM];
#pragma unroll
    for (int t = 0; t < MaxM; ++t) {
      a[t] = (t < M) ? dot8_packed_bf16(w, xb[t]) : 0.f;
    }
    if constexpr (MaxM == 8) {
      const float s0 = warp_sum4(a[0], a[1], a[2], a[3], lane);
      const float s1 = warp_sum4(a[4], a[5], a[6], a[7], lane);
      if ((lane & 7) == 0) {
        const int g = lane >> 3;
        s_part[warp][j][g] = s0;
        s_part[warp][j][4 + g] = s1;
      }
    } else {
#pragma unroll
      for (int t = 0; t < MaxM; ++t) {
        const float sv = warp_sum(a[t]);
        if (lane == 0) s_part[warp][j][t] = sv;
      }
    }
  }

  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

  const int total_items = kFuseRows * M;
  if (tid < total_items) {
    const int j = tid / M;
    const int t = tid % M;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kDownWarps; ++w) v += s_part[w][j][t];
    st_shared_rank0(&s_cta[s][j][t], v);
  }

  asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

  if (s != 0) return;

  if (tid < total_items) {
    const int j = tid / M;
    const int t = tid % M;
    const int row = group * kFuseRows + j;
    float v = s_cta[0][j][t] + s_cta[1][j][t] + s_cta[2][j][t] + s_cta[3][j][t];
    if constexpr (IsFp8) v *= s_down[row];
    const float sv = v * 0.25f;
    const float act = sv / (1.0f + __expf(-sv));
    r_out[static_cast<size_t>(t) * kHcRank + row] = __float2bfloat16_rn(act);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Up Projection + 4-Stream Sigmoid Gated Combine -> [M, 2048]
// Each warp owns 1 output column j across all 4 streams g=0..3 (rows g*2048 + j).
// 2 warps/CTA -> 1024 CTAs, K=256 (8 vals/lane = 1 single K step!).
// Computes out[t, j] = 0.25 * sum_{g=0..3} sigmoid(dot(r[t], W_up[g*2048+j])) * x[t, g*2048+j].
// ---------------------------------------------------------------------------
template <bool IsFp8, bool EnablePdl, int MaxM>
__global__ __launch_bounds__(64, 8) void qw_hc_up_kernel(
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ x_in,
    const void* __restrict__ w_up,
    const float* __restrict__ s_up,
    __nv_bfloat16* __restrict__ out,
    int M) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col_j = static_cast<int>(blockIdx.x) * 2 + warp;
  if (col_j >= kHcHidden) return;
  const int k0 = lane * 8;

  // Preload weights for streams g=0..3 before PDL wait
  uint2 wq_fp8[4];
  uint4 wq_bf16[4];
  float rs[4];
  if constexpr (IsFp8) {
    const auto* wp = static_cast<const uint8_t*>(w_up);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int row = g * kHcHidden + col_j;
      wq_fp8[g] = ld_u64_cg(wp + static_cast<size_t>(row) * kHcRank + k0);
      rs[g] = s_up[row];
    }
  } else {
    const auto* wp = static_cast<const __nv_bfloat16*>(w_up);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int row = g * kHcHidden + col_j;
      wq_bf16[g] = ld_u128_cg(wp + static_cast<size_t>(row) * kHcRank + k0);
      rs[g] = 1.0f;
    }
  }

  if constexpr (EnablePdl) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
  }

  uint4 rb[MaxM];
#pragma unroll
  for (int t = 0; t < MaxM; ++t) {
    rb[t] = (t < M) ? *reinterpret_cast<const uint4*>(r_in + static_cast<size_t>(t) * kHcRank + k0)
                    : make_uint4(0, 0, 0, 0);
  }

  float sum_lo = 0.0f;
  float sum_hi = 0.0f;
  const int tok_lo = (MaxM == 8) ? (lane >> 3) : 0;
  const int tok_hi = (MaxM == 8) ? (4 + (lane >> 3)) : 1;

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float w[8];
    if constexpr (IsFp8) {
      decode_e4m3x8(wq_fp8[g], w);
    } else {
      decode_bf16x8(wq_bf16[g], w);
    }
    float a[MaxM];
#pragma unroll
    for (int t = 0; t < MaxM; ++t) {
      a[t] = (t < M) ? dot8_packed_bf16(w, rb[t]) : 0.f;
    }
    if constexpr (MaxM == 8) {
      const float s0 = warp_sum4(a[0], a[1], a[2], a[3], lane);
      const float s1 = warp_sum4(a[4], a[5], a[6], a[7], lane);
      if ((lane & 7) == 0) {
        if (tok_lo < M) {
          const float gate = 1.0f / (1.0f + __expf(-(s0 * rs[g])));
          const float xv = __bfloat162float(x_in[static_cast<size_t>(tok_lo) * kHcWidth + g * kHcHidden + col_j]);
          sum_lo = fmaf(gate, xv, sum_lo);
        }
        if (tok_hi < M) {
          const float gate = 1.0f / (1.0f + __expf(-(s1 * rs[g])));
          const float xv = __bfloat162float(x_in[static_cast<size_t>(tok_hi) * kHcWidth + g * kHcHidden + col_j]);
          sum_hi = fmaf(gate, xv, sum_hi);
        }
      }
    } else {
      const float s0 = warp_sum(a[0]);
      const float s1 = (M > 1) ? warp_sum(a[1]) : 0.0f;
      if (lane == 0) {
        const float gate0 = 1.0f / (1.0f + __expf(-(s0 * rs[g])));
        const float xv0 = __bfloat162float(x_in[static_cast<size_t>(0) * kHcWidth + g * kHcHidden + col_j]);
        sum_lo = fmaf(gate0, xv0, sum_lo);
        if (M > 1) {
          const float gate1 = 1.0f / (1.0f + __expf(-(s1 * rs[g])));
          const float xv1 = __bfloat162float(x_in[static_cast<size_t>(1) * kHcWidth + g * kHcHidden + col_j]);
          sum_hi = fmaf(gate1, xv1, sum_hi);
        }
      }
    }
  }

  if constexpr (MaxM == 8) {
    if ((lane & 7) == 0) {
      if (tok_lo < M) out[static_cast<size_t>(tok_lo) * kHcHidden + col_j] = __float2bfloat16_rn(sum_lo * 0.25f);
      if (tok_hi < M) out[static_cast<size_t>(tok_hi) * kHcHidden + col_j] = __float2bfloat16_rn(sum_hi * 0.25f);
    }
  } else {
    if (lane == 0) {
      out[static_cast<size_t>(0) * kHcHidden + col_j] = __float2bfloat16_rn(sum_lo * 0.25f);
      if (M > 1) out[static_cast<size_t>(1) * kHcHidden + col_j] = __float2bfloat16_rn(sum_hi * 0.25f);
    }
  }
}

template <bool IsFp8, bool EnablePdl>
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
    const int M = static_cast<int>(x.size(0));
    if (M <= 0 || M > 8) return;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    constexpr int kClusters = kHcRank / kFuseRows;  // 32
    constexpr int kUpBlocks = kHcHidden / 2;        // 1024

    if (M <= 2) {
      LaunchKernel(dim3(kClusters * 4), kDownThreads, stream)
          .enable_pdl(EnablePdl)(
              qw_hc_down_kernel<IsFp8, EnablePdl, 2>,
              static_cast<const __nv_bfloat16*>(x.data_ptr()),
              w_down.data_ptr(),
              static_cast<const float*>(s_down.data_ptr()),
              static_cast<__nv_bfloat16*>(r_buf.data_ptr()),
              M);
      LaunchKernel(dim3(kUpBlocks), 64, stream)
          .enable_pdl(EnablePdl)(
              qw_hc_up_kernel<IsFp8, EnablePdl, 2>,
              static_cast<const __nv_bfloat16*>(r_buf.data_ptr()),
              static_cast<const __nv_bfloat16*>(x.data_ptr()),
              w_up.data_ptr(),
              static_cast<const float*>(s_up.data_ptr()),
              static_cast<__nv_bfloat16*>(out.data_ptr()),
              M);
    } else {
      LaunchKernel(dim3(kClusters * 4), kDownThreads, stream)
          .enable_pdl(EnablePdl)(
              qw_hc_down_kernel<IsFp8, EnablePdl, 8>,
              static_cast<const __nv_bfloat16*>(x.data_ptr()),
              w_down.data_ptr(),
              static_cast<const float*>(s_down.data_ptr()),
              static_cast<__nv_bfloat16*>(r_buf.data_ptr()),
              M);
      LaunchKernel(dim3(kUpBlocks), 64, stream)
          .enable_pdl(EnablePdl)(
              qw_hc_up_kernel<IsFp8, EnablePdl, 8>,
              static_cast<const __nv_bfloat16*>(r_buf.data_ptr()),
              static_cast<const __nv_bfloat16*>(x.data_ptr()),
              w_up.data_ptr(),
              static_cast<const float*>(s_up.data_ptr()),
              static_cast<__nv_bfloat16*>(out.data_ptr()),
              M);
    }
  }
};

}  // namespace sm120_qw_hc_mix
}  // namespace sglang
