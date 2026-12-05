/***************************************************************************************************
 * Native SM120 PTX W4A8 (NVFP4 weights x FP8 activations) Grouped MoE Prefill GEMM (v4).
 *
 * Tile: BM=128 tokens x BN=128 output channels, BK=64, 8 warps (256 threads), 36 KB SMEM.
 *   - 2 M-warps x 4 N-warps: each warp computes 64x32 (4 M-tiles x 4 N-tiles = 16 FP8 MMAs/k=32).
 *   - 100% async cp.async pipeline for A, B, and block-16 scales S.
 *   - ldmatrix.sync.aligned.m8n8.x4 for A loads.
 *   - Packed 4-byte __nv_bfloat162 stores for fc1; fused L2-resident FP32 atomicAdd for fc2.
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
namespace sm120_w4a8_moe_prefill {
using namespace device;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return out;
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint8_t packed2) {
  uint32_t out;
  uint32_t in32 = packed2;
  asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
      : "=r"(out)
      : "r"(in32));
  return out;
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

__device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2(uint32_t f16x2) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(f16x2));
  return out;
}

__device__ __forceinline__ uint32_t dequant_fp4x4_to_fp8x4(uint16_t packed4, uint32_t sf_div8_x2) {
  uint8_t lo = static_cast<uint8_t>(packed4 & 0xffu);
  uint8_t hi = static_cast<uint8_t>(packed4 >> 8);
  uint32_t f01 = mul_f16x2(cvt_e2m1x2_to_f16x2(lo), sf_div8_x2);
  uint32_t f23 = mul_f16x2(cvt_e2m1x2_to_f16x2(hi), sf_div8_x2);
  uint16_t q01 = cvt_f16x2_to_e4m3x2(f01);
  uint16_t q23 = cvt_f16x2_to_e4m3x2(f23);
  return static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
}

__device__ __forceinline__ void load_a_ldmatrix(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const uint8_t* ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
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
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t sf_index_dyn(uint32_t row, uint32_t group, uint32_t G) {
  return (row / 128u) * (128u * G) + (row % 32u) * 16u + ((row % 128u) / 32u) * 4u + (group / 4u) * 512u + (group % 4u);
}

template <bool IsFc2, uint32_t TopK, bool LinearScales = false>
__global__ __launch_bounds__(256) void w4a8_moe_prefill_kernel(
    const uint8_t* __restrict__ A,        // [M_in, K] fp8_e4m3
    const float* __restrict__ A_scale,    // [M_in] fp32 per-token scale
    const uint8_t* __restrict__ W,        // [E, N, K/2] packed nvfp4
    const uint8_t* __restrict__ W_sf,     // [E, N, K/16] swizzled e4m3
    const float* __restrict__ W_s2,       // [E] fp32 weight_scale_2
    const float* __restrict__ topk_w,     // [num_valid_routes] fp32 (used when IsFc2)
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    void* __restrict__ C_out,             // bf16 [num_valid_routes, N] if !IsFc2 else fp32 [M, N]
    uint32_t num_valid_routes,
    uint32_t N,
    uint32_t K) {
  constexpr uint32_t BM = 128u;
  constexpr uint32_t BN = 128u;
  constexpr uint32_t BK = 64u;
  constexpr uint32_t A_STRIDE = 80u;
  constexpr uint32_t B_STRIDE = 48u;
  constexpr uint32_t S_STRIDE = 8u;

  uint32_t m_blk = blockIdx.y;
  uint32_t num_padded = static_cast<uint32_t>(*num_tokens_post_padded);
  if (m_blk * BM >= num_padded) return;

  int32_t expert_i = expert_ids[m_blk];
  if (expert_i < 0) return;
  uint32_t expert = static_cast<uint32_t>(expert_i);

  uint32_t n_base = blockIdx.x * BN;
  if (n_base >= N) return;

  uint32_t tid = threadIdx.x;
  uint32_t warp = tid >> 5;
  uint32_t lane = tid & 31u;

  __shared__ __align__(16) uint8_t A_smem[2][BM * A_STRIDE];
  __shared__ __align__(16) uint8_t B_smem[2][BN * B_STRIDE];
  __shared__ __align__(16) uint8_t S_smem[2][BN * S_STRIDE];
  __shared__ int32_t s_routes[BM];
  __shared__ uint32_t s_a_rows[BM];
  __shared__ float s_row_scale[BM];

  float w_s2_x8 = W_s2[expert] * 8.0f;

  if (tid < BM) {
    int32_t r = sorted_token_ids[m_blk * BM + tid];
    bool valid = (r >= 0 && static_cast<uint32_t>(r) < num_valid_routes);
    s_routes[tid] = valid ? r : -1;
    uint32_t a_row = valid ? (IsFc2 ? static_cast<uint32_t>(r) : (static_cast<uint32_t>(r) / TopK)) : 0u;
    s_a_rows[tid] = a_row;
    float rs = valid ? (A_scale[a_row] * w_s2_x8) : 0.f;
    if constexpr (IsFc2) {
      if (valid) rs *= topk_w[static_cast<uint32_t>(r)];
    }
    s_row_scale[tid] = rs;
  }
  __syncthreads();

  const uint32_t G = K >> 4;
  const uint32_t K_half = K >> 1;
  const uint8_t* W_exp = W + static_cast<size_t>(expert) * N * K_half;
  const uint8_t* S_exp = W_sf + static_cast<size_t>(expert) * N * G;

  auto prefetch_stage = [&](uint32_t buf, uint32_t k0) {
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
      uint32_t idx = tid + i * 256u;
      uint32_t r = idx >> 2;
      uint32_t col = (idx & 3u) * 16u;
      uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(A_smem[buf] + r * A_STRIDE + col));
      bool valid = (s_routes[r] >= 0);
      const uint8_t* src = A + static_cast<size_t>(s_a_rows[r]) * K + k0 + col;
      uint32_t bytes = valid ? 16u : 0u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    {
      uint32_t r = tid >> 1;
      uint32_t col = (tid & 1u) * 16u;
      uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(B_smem[buf] + r * B_STRIDE + col));
      uint32_t gn = n_base + r;
      uint32_t bytes = (gn < N) ? 16u : 0u;
      const uint8_t* src = W_exp + static_cast<size_t>(bytes ? gn : 0u) * K_half + (k0 >> 1) + col;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    if (tid < BN) {
      uint32_t gn = n_base + tid;
      uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(S_smem[buf] + tid * S_STRIDE));
      uint32_t bytes = (gn < N) ? 4u : 0u;
      const uint8_t* src =
          S_exp + (bytes ? (LinearScales ? (static_cast<size_t>(gn) * G + (k0 >> 4))
                                         : static_cast<size_t>(sf_index_dyn(gn, k0 >> 4, G)))
                         : 0u);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  const uint32_t kSteps = K / BK;
  prefetch_stage(0u, 0u);

  const uint32_t warp_m = warp >> 2;
  const uint32_t warp_n = warp & 3u;
  const uint32_t w_m0 = warp_m * 64u;
  const uint32_t w_n0 = warp_n * 32u;

  float acc[4][4][4];
#pragma unroll
  for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni][0] = 0.f;
      acc[mi][ni][1] = 0.f;
      acc[mi][ni][2] = 0.f;
      acc[mi][ni][3] = 0.f;
    }
  }

  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t ld_row_off = lane & 15u;
  const uint32_t ld_col_off = (lane >> 4) * 16u;
  const uint32_t f16_eighth_x2 = 0x30003000u;

  for (uint32_t step = 0u; step < kSteps; ++step) {
    uint32_t buf = step & 1u;
    if (step + 1u < kSteps) {
      prefetch_stage(buf ^ 1u, (step + 1u) * BK);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();

    const uint8_t* As = A_smem[buf];
    const uint8_t* Bs = B_smem[buf];
    const uint8_t* Ss = S_smem[buf];

#pragma unroll
    for (uint32_t kk = 0u; kk < 2u; ++kk) {
      uint32_t k_byte_a = kk * 32u;
      uint32_t k_byte_b = kk * 16u;

      uint32_t b0[4], b1[4];
#pragma unroll
      for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t b_row = w_n0 + ni * 8u + g;
        uint16_t sf_pair = *reinterpret_cast<const uint16_t*>(Ss + b_row * S_STRIDE + kk * 2u);
        uint32_t sf_f16x2 = mul_f16x2(cvt_e4m3x2_to_f16x2(sf_pair), f16_eighth_x2);
        uint32_t sf0_x2 = __byte_perm(sf_f16x2, sf_f16x2, 0x1010);
        uint32_t sf1_x2 = __byte_perm(sf_f16x2, sf_f16x2, 0x3232);

        uint16_t p0 = *reinterpret_cast<const uint16_t*>(Bs + b_row * B_STRIDE + k_byte_b + 2u * t);
        uint16_t p1 = *reinterpret_cast<const uint16_t*>(Bs + b_row * B_STRIDE + k_byte_b + 8u + 2u * t);
        b0[ni] = dequant_fp4x4_to_fp8x4(p0, sf0_x2);
        b1[ni] = dequant_fp4x4_to_fp8x4(p1, sf1_x2);
      }

#pragma unroll
      for (uint32_t mi = 0u; mi < 4u; ++mi) {
        uint32_t a0, a1, a2, a3;
        load_a_ldmatrix(a0, a1, a2, a3, As + (w_m0 + mi * 16u + ld_row_off) * A_STRIDE + k_byte_a + ld_col_off);

#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
          mma_m16n8k32_e4m3(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a0, a1, a2, a3, b0[ni], b1[ni]);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!IsFc2) {
    __nv_bfloat16* C = static_cast<__nv_bfloat16*>(C_out);
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      uint32_t m0 = w_m0 + mi * 16u + g;
      uint32_t m1 = m0 + 8u;
      int32_t route0 = s_routes[m0];
      int32_t route1 = s_routes[m1];
      float rs0 = s_row_scale[m0];
      float rs1 = s_row_scale[m1];
#pragma unroll
      for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t c0 = n_base + w_n0 + ni * 8u + 2u * t;
        if (c0 + 1u < N) {
          if (route0 >= 0) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc[mi][ni][0] * rs0, acc[mi][ni][1] * rs0);
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<size_t>(route0) * N + c0) = v;
          }
          if (route1 >= 0) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc[mi][ni][2] * rs1, acc[mi][ni][3] * rs1);
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<size_t>(route1) * N + c0) = v;
          }
        }
      }
    }
  } else {
    float* out_f32 = static_cast<float*>(C_out);
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      uint32_t m0 = w_m0 + mi * 16u + g;
      uint32_t m1 = m0 + 8u;
      int32_t route0 = s_routes[m0];
      int32_t route1 = s_routes[m1];
      float rs0 = s_row_scale[m0];
      float rs1 = s_row_scale[m1];
#pragma unroll
      for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t c0 = n_base + w_n0 + ni * 8u + 2u * t;
        if (c0 + 1u < N) {
          if (route0 >= 0) {
            size_t base0 = static_cast<size_t>(static_cast<uint32_t>(route0) / TopK) * N + c0;
            atomicAdd(out_f32 + base0, acc[mi][ni][0] * rs0);
            atomicAdd(out_f32 + base0 + 1u, acc[mi][ni][1] * rs0);
          }
          if (route1 >= 0) {
            size_t base1 = static_cast<size_t>(static_cast<uint32_t>(route1) / TopK) * N + c0;
            atomicAdd(out_f32 + base1, acc[mi][ni][2] * rs1);
            atomicAdd(out_f32 + base1 + 1u, acc[mi][ni][3] * rs1);
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(256) void cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t n_pairs) {
  uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= n_pairs) return;
  float2 v = reinterpret_cast<const float2*>(src)[idx];
  reinterpret_cast<__nv_bfloat162*>(dst)[idx] = __floats2bfloat162_rn(v.x, v.y);
}

template <bool IsFc2, uint32_t TopK, bool LinearScales = false>
struct Sm120W4A8MoePrefill {
  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView a_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_sf,
      const tvm::ffi::TensorView w_s2,
      const tvm::ffi::TensorView topk_w,
      const tvm::ffi::TensorView sorted_token_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_tokens_post_padded,
      tvm::ffi::TensorView c,
      tvm::ffi::TensorView out_bf16,
      int64_t num_valid_routes) {
    using namespace host;
    const uint32_t N = static_cast<uint32_t>(w.size(1));
    const uint32_t K = static_cast<uint32_t>(w.size(2)) * 2u;
    const uint32_t num_blocks = static_cast<uint32_t>(expert_ids.size(0));
    if (num_blocks == 0 || N == 0 || K == 0) return;

    const DLDevice device = a.device();
    cudaStream_t stream = LaunchKernel::resolve_device(device);

    const dim3 grid((N + 127u) / 128u, num_blocks, 1);
    const dim3 block(256u, 1, 1);

    LaunchKernel(grid, block, stream)(
        w4a8_moe_prefill_kernel<IsFc2, TopK, LinearScales>,
        static_cast<const uint8_t*>(a.data_ptr()),
        static_cast<const float*>(a_scale.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const uint8_t*>(w_sf.data_ptr()),
        static_cast<const float*>(w_s2.data_ptr()),
        static_cast<const float*>(topk_w.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        c.data_ptr(),
        static_cast<uint32_t>(num_valid_routes),
        N,
        K);

    if constexpr (IsFc2) {
      const uint32_t M = static_cast<uint32_t>(out_bf16.size(0));
      const uint32_t n_pairs = (M * N) / 2u;
      LaunchKernel((n_pairs + 255u) / 256u, 256u, stream)(
          cast_f32_to_bf16_kernel,
          static_cast<const float*>(c.data_ptr()),
          static_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
          n_pairs);
    }
  }
};

}  // namespace sm120_w4a8_moe_prefill
}  // namespace sglang
