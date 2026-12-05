/***************************************************************************************************
 * Native SM120 Per-Sequence Draft Supplement Scorer (<= 512 out-of-draft-vocab rows of full lm_head).
 *
 * Adapted for SGLang from qwengine:src/kernels/dflash/dflash.cu (Apache-2.0):
 *   - Complements the L2-resident 32K/49K draft head by scoring up to 512 active prompt/output
 *     rare tokens (identifiers, domain terms, CJK, etc.) directly from the full target lm_head
 *     (FP8 on W4A8, untouched BF16 on Official FP8), restoring 100% full acceptance length!
 *   - Writes -65504.0 (or -inf in f32) for unused supplement slots r >= *supp_count_dev so a
 *     fixed-shape CUDA graph can always run torch.topk(supp_logits, K) with zero dynamic sync.
 **************************************************************************************************/
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace sm120_dflash_supp {
using namespace device;

constexpr int kMaxSupp = 512;
constexpr int kHidden = 2048;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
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

__global__ __launch_bounds__(128) void dflash_score_supp_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int rows,
    const uint8_t* __restrict__ lm_codes,
    const float* __restrict__ lm_scales,
    const int32_t* __restrict__ supp_ids,
    const int32_t* __restrict__ supp_count_dev,
    float* __restrict__ supp_logits) {
  const int n_supp = min(*supp_count_dev, kMaxSupp);
  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = static_cast<int>(blockIdx.x) * 4 + warp;
  if (r >= kMaxSupp) return;

  if (r >= n_supp) {
    for (int s = lane; s < rows; s += 32) {
      supp_logits[static_cast<size_t>(s) * kMaxSupp + r] = -INFINITY;
    }
    return;
  }

  const int32_t tok = supp_ids[r];
  const uint8_t* wrow = lm_codes + static_cast<size_t>(tok) * kHidden;
  const float scale = lm_scales[tok];

  // Fast specialized path for bs=1 (rows <= 7): single pass over weights for all 7 rows!
  if (rows <= 7) {
    float acc[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < 4; ++c) {
      const int col = (c * 32 + lane) * 16;
      const uint4 wq = *reinterpret_cast<const uint4*>(wrow + col);
      const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
      float wf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        wf[4 * i + 0] = a.x;
        wf[4 * i + 1] = a.y;
        wf[4 * i + 2] = b.x;
        wf[4 * i + 3] = b.y;
      }
#pragma unroll
      for (int s = 0; s < 7; ++s) {
        if (s < rows) {
          const __nv_bfloat16* xp = x + static_cast<size_t>(s) * kHidden + col;
          const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
          const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
          const auto* xb0 = reinterpret_cast<const __nv_bfloat16*>(&xv0);
          const auto* xb1 = reinterpret_cast<const __nv_bfloat16*>(&xv1);
          float a = acc[s];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb0[j]), a);
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[8 + j], __bfloat162float(xb1[j]), a);
          acc[s] = a;
        }
      }
    }
    const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    const float s1 = warp_sum4(acc[4], acc[5], acc[6], 0.0f, lane);
    if ((lane & 7) == 0) {
      const int g = lane >> 3;
      if (g < rows) supp_logits[static_cast<size_t>(g) * kMaxSupp + r] = s0 * scale;
      if (g < 3 && (4 + g) < rows) {
        supp_logits[static_cast<size_t>(4 + g) * kMaxSupp + r] = s1 * scale;
      }
    }
    return;
  }

  // General multi-batch path (rows > 7, c=2..32): process 4 rows at a time reusing decoded weights!
  for (int s0 = 0; s0 < rows; s0 += 4) {
    const int rem = min(4, rows - s0);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < 4; ++c) {
      const int col = (c * 32 + lane) * 16;
      const uint4 wq = *reinterpret_cast<const uint4*>(wrow + col);
      const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
      float wf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        wf[4 * i + 0] = a.x;
        wf[4 * i + 1] = a.y;
        wf[4 * i + 2] = b.x;
        wf[4 * i + 3] = b.y;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u < rem) {
          const __nv_bfloat16* xp = x + static_cast<size_t>(s0 + u) * kHidden + col;
          const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
          const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
          const auto* xb0 = reinterpret_cast<const __nv_bfloat16*>(&xv0);
          const auto* xb1 = reinterpret_cast<const __nv_bfloat16*>(&xv1);
          float a = acc[u];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb0[j]), a);
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[8 + j], __bfloat162float(xb1[j]), a);
          acc[u] = a;
        }
      }
    }
    const float sum4 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    if ((lane & 7) == 0) {
      const int g = lane >> 3;
      if (g < rem) supp_logits[static_cast<size_t>(s0 + g) * kMaxSupp + r] = sum4 * scale;
    }
  }
}

__global__ __launch_bounds__(128) void dflash_score_supp_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    int rows,
    const __nv_bfloat16* __restrict__ lm_weight,
    const int32_t* __restrict__ supp_ids,
    const int32_t* __restrict__ supp_count_dev,
    float* __restrict__ supp_logits) {
  const int n_supp = min(*supp_count_dev, kMaxSupp);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = static_cast<int>(blockIdx.x) * 4 + warp;
  if (r >= kMaxSupp) return;

  if (r >= n_supp) {
    for (int s = lane; s < rows; s += 32) {
      supp_logits[static_cast<size_t>(s) * kMaxSupp + r] = -INFINITY;
    }
    return;
  }

  const int32_t tok = supp_ids[r];
  const __nv_bfloat16* wrow = lm_weight + static_cast<size_t>(tok) * kHidden;

  if (rows <= 7) {
    float acc[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int col = lane * 8; col < kHidden; col += 256) {
      const uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
      const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
#pragma unroll
      for (int s = 0; s < 7; ++s) {
        if (s < rows) {
          const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(s) * kHidden + col);
          const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
          float a = acc[s];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb[j]), a);
          acc[s] = a;
        }
      }
    }
    const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    const float s1 = warp_sum4(acc[4], acc[5], acc[6], 0.0f, lane);
    if ((lane & 7) == 0) {
      const int g = lane >> 3;
      if (g < rows) supp_logits[static_cast<size_t>(g) * kMaxSupp + r] = s0;
      if (g < 3 && (4 + g) < rows) {
        supp_logits[static_cast<size_t>(4 + g) * kMaxSupp + r] = s1;
      }
    }
    return;
  }

  for (int s0 = 0; s0 < rows; s0 += 4) {
    const int rem = min(4, rows - s0);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int col = lane * 8; col < kHidden; col += 256) {
      const uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
      const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u < rem) {
          const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(s0 + u) * kHidden + col);
          const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
          float a = acc[u];
#pragma unroll
          for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb[j]), a);
          acc[u] = a;
        }
      }
    }
    const float sum4 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    if ((lane & 7) == 0) {
      const int g = lane >> 3;
      if (g < rem) supp_logits[static_cast<size_t>(s0 + g) * kMaxSupp + r] = sum4;
    }
  }
}

__device__ __forceinline__ uint64_t score_id_key(float score, uint32_t idx) {
  uint32_t bits = __float_as_uint(score);
  uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xffffffffu - idx);
}

__device__ __forceinline__ float key_to_score(uint64_t k) {
  uint32_t ord = static_cast<uint32_t>(k >> 32);
  uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t key_to_idx(uint64_t k) {
  return 0xffffffffu - static_cast<uint32_t>(k & 0xffffffffu);
}

__device__ __forceinline__ uint64_t warp_sort32_desc(uint64_t v, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool lo_lane = ((lane & stride) == 0);
      const bool take_max = (lo_lane != asc);
      v = take_max ? (v > o ? v : o) : (v < o ? v : o);
    }
  }
  return v;
}

__device__ __forceinline__ uint64_t warp_merge_top16(uint64_t top16, uint64_t in16, int lane) {
  const uint64_t from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
  const uint64_t v = (lane < 16) ? top16 : from_lo;
  return warp_sort32_desc(v, lane);
}

// Fused 1-CTA-per-row merge of main top-16 (BF16/FP32) + up to 512 supplement logits -> global top-16.
// Encodes slot index in low 32 bits: 0..15 = main_ids[row, idx], 16..527 = supp_ids[idx - 16].
template <int TopK>
__global__ __launch_bounds__(256) void dflash_merge_top16_kernel(
    const __nv_bfloat16* __restrict__ main_vals,  // [rows, TopK]
    const int64_t* __restrict__ main_ids,         // [rows, TopK]
    const float* __restrict__ supp_logits,        // [rows, 512]
    const int32_t* __restrict__ supp_ids,         // [512]
    const int32_t* __restrict__ supp_count_dev,   // [1]
    float* __restrict__ out_vals,                 // [rows, TopK]
    int64_t* __restrict__ out_ids) {              // [rows, TopK]
  static_assert(TopK == 16, "TopK must be 16");
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int n_supp = min(*supp_count_dev, kMaxSupp);
  const size_t m_off = static_cast<size_t>(row) * TopK;

  if (n_supp <= 0) {
    if (tid < TopK) {
      out_vals[m_off + tid] = __bfloat162float(main_vals[m_off + tid]);
      out_ids[m_off + tid] = main_ids[m_off + tid];
    }
    return;
  }

  const float* srow = supp_logits + static_cast<size_t>(row) * kMaxSupp;
  uint64_t stop16 = 0ull;
  for (int base = warp * 32; base < n_supp; base += 256) {
    const int j = base + lane;
    const uint64_t key = (j < n_supp) ? score_id_key(srow[j], static_cast<uint32_t>(16 + j)) : 0ull;
    const uint64_t thresh = __shfl_sync(0xffffffffu, stop16, 15);
    if (__any_sync(0xffffffffu, key > thresh)) {
      if ((__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u) {
        stop16 = warp_merge_top16(stop16, key, lane);
      }
      const uint64_t hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
      const uint64_t thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
      if ((__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u) {
        stop16 = warp_merge_top16(stop16, hi_key, lane);
      }
    }
  }

  __shared__ uint64_t smem[8][16];
  if (lane < 16) smem[warp][lane] = stop16;
  __syncthreads();

  if (warp == 0) {
    uint64_t merged =
        (lane < 16) ? score_id_key(__bfloat162float(main_vals[m_off + lane]), static_cast<uint32_t>(lane))
                    : 0ull;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint64_t cand = (lane < 16) ? smem[w][lane] : 0ull;
      merged = warp_merge_top16(merged, cand, lane);
    }
    if (lane < 16) {
      const uint32_t slot = key_to_idx(merged);
      out_vals[m_off + lane] = key_to_score(merged);
      out_ids[m_off + lane] = (slot < 16u) ? main_ids[m_off + slot] : static_cast<int64_t>(supp_ids[slot - 16u]);
    }
  }
}

struct Sm120DflashSuppFp8 {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView lm_codes,
      const tvm::ffi::TensorView lm_scales,
      const tvm::ffi::TensorView supp_ids,
      const tvm::ffi::TensorView supp_count,
      const tvm::ffi::TensorView main_vals,
      const tvm::ffi::TensorView main_ids,
      tvm::ffi::TensorView supp_logits,
      tvm::ffi::TensorView out_vals,
      tvm::ffi::TensorView out_ids) {
    using namespace host;
    const int rows = static_cast<int>(x.size(0));
    if (rows <= 0) return;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    LaunchKernel(dim3(kMaxSupp / 4), 128, stream)(
        dflash_score_supp_fp8_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        rows,
        static_cast<const uint8_t*>(lm_codes.data_ptr()),
        static_cast<const float*>(lm_scales.data_ptr()),
        static_cast<const int32_t*>(supp_ids.data_ptr()),
        static_cast<const int32_t*>(supp_count.data_ptr()),
        static_cast<float*>(supp_logits.data_ptr()));
    LaunchKernel(dim3(static_cast<unsigned>(rows)), 256, stream)(
        dflash_merge_top16_kernel<16>,
        static_cast<const __nv_bfloat16*>(main_vals.data_ptr()),
        static_cast<const int64_t*>(main_ids.data_ptr()),
        static_cast<const float*>(supp_logits.data_ptr()),
        static_cast<const int32_t*>(supp_ids.data_ptr()),
        static_cast<const int32_t*>(supp_count.data_ptr()),
        static_cast<float*>(out_vals.data_ptr()),
        static_cast<int64_t*>(out_ids.data_ptr()));
  }
};

struct Sm120DflashSuppBf16 {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView lm_weight,
      const tvm::ffi::TensorView supp_ids,
      const tvm::ffi::TensorView supp_count,
      const tvm::ffi::TensorView main_vals,
      const tvm::ffi::TensorView main_ids,
      tvm::ffi::TensorView supp_logits,
      tvm::ffi::TensorView out_vals,
      tvm::ffi::TensorView out_ids) {
    using namespace host;
    const int rows = static_cast<int>(x.size(0));
    if (rows <= 0) return;
    cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    LaunchKernel(dim3(kMaxSupp / 4), 128, stream)(
        dflash_score_supp_bf16_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        rows,
        static_cast<const __nv_bfloat16*>(lm_weight.data_ptr()),
        static_cast<const int32_t*>(supp_ids.data_ptr()),
        static_cast<const int32_t*>(supp_count.data_ptr()),
        static_cast<float*>(supp_logits.data_ptr()));
    LaunchKernel(dim3(static_cast<unsigned>(rows)), 256, stream)(
        dflash_merge_top16_kernel<16>,
        static_cast<const __nv_bfloat16*>(main_vals.data_ptr()),
        static_cast<const int64_t*>(main_ids.data_ptr()),
        static_cast<const float*>(supp_logits.data_ptr()),
        static_cast<const int32_t*>(supp_ids.data_ptr()),
        static_cast<const int32_t*>(supp_count.data_ptr()),
        static_cast<float*>(out_vals.data_ptr()),
        static_cast<int64_t*>(out_ids.data_ptr()));
  }
};

}  // namespace sm120_dflash_supp
}  // namespace sglang
