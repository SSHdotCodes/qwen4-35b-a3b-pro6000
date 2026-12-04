#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct HcCombineNormParams {
  const void* block_output;     // [M, H]
  const void* residual;         // [M, HC * H]
  const void* normed_residual;  // [M, HC * H]
  const void* inject_weight;    // [HC, HC * H]
  const void* norm_weight;      // [HC * H]
  void* combined;               // [M, HC * H]
  void* normalized;             // [M, HC * H]
  float* partials;              // [M, 8, HC] (only for split path)
  float eps;
};

/**
 * Large-M fused combine + per-branch GemmaRMSNorm (1 CTA per token, 256 threads).
 * For HC=4, H=2048: kVecLen=8 -> kVecsPerBranch = 256 == kNumThreads!
 * Each iteration b in [0..HC) processes exactly branch b across all 256 threads,
 * eliminating the 134 MB combined-tensor re-read at M=8192 and loading block_output once.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_combine_norm_large_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kNumThreads = 256;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
  static_assert(kVecsPerBranch == kNumThreads, "Large kernel expects H == 2048");

  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane = tid % kWarpThreads;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);
  const auto nw_ptr = static_cast<const Float*>(params.norm_weight);
  const auto comb_ptr = pointer::offset<Float>(params.combined, static_cast<int64_t>(m) * kRowSize);
  const auto norm_ptr = pointer::offset<Float>(params.normalized, static_cast<int64_t>(m) * kRowSize);

  PDLWaitPrimary<kUsePDL>();

  // Phase 1: gate dot products a[m, c] = 2 * sigmoid(dot(n, w[c]) / HC)
  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = gmem.load(n_ptr, j);
  }

  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const auto wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const Storage w_vec = gmem.load(wc_ptr, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    acc[c] = warp::reduce_sum(sum);
  }

  __shared__ float smem[kHcCount][kNumWarps];
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = acc[c];
    }
  }
  __syncthreads();

  __shared__ float a_shared[kHcCount];
  if (tid < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += smem[tid][w];
    }
    a_shared[tid] = 2.0f / (1.0f + math::exp(-total / kHcCount));
  }
  __syncthreads();

  // Load block_output once and reuse across all kHcCount branches!
  Storage y_vec;
  y_vec.load(y_ptr, tid);

  __shared__ float rms_smem[kWarpThreads];

  // Phase 2: per-branch combine + GemmaRMSNorm in registers (zero re-read of combined!).
#pragma unroll
  for (uint32_t b = 0; b < kHcCount; ++b) {
    const float a = a_shared[b];
    const Storage r_vec = gmem.load(r_ptr, b);
    const Storage nw_vec = gmem.load(nw_ptr, b);
    Storage out_vec;
    float sum_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
      // Accumulate variance from the BF16-rounded combined value to match GroupedGemmaRMSNorm.
      const auto [ox, oy] = cast<fp32x2_t>(out_vec[i]);
      sum_sq += ox * ox + oy * oy;
    }
    gmem.store(comb_ptr, out_vec, b);

    sum_sq = warp::reduce_sum(sum_sq);
    if (lane == 0) rms_smem[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
      const float local_s = lane < kNumWarps ? rms_smem[lane] : 0.0f;
      const float tot_s = warp::reduce_sum(local_s);
      rms_smem[lane] = math::rsqrt(tot_s / static_cast<float>(kHiddenSize) + params.eps);
    }
    __syncthreads();
    const float inv_rms = rms_smem[warp_id];

    Storage norm_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [ox, oy] = cast<fp32x2_t>(out_vec[i]);
      const auto [wx, wy] = cast<fp32x2_t>(nw_vec[i]);
      norm_vec[i] = cast<Float2>(fp32x2_t{ox * inv_rms * (1.0f + wx), oy * inv_rms * (1.0f + wy)});
    }
    gmem.store(norm_ptr, norm_vec, b);
  }

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * Small-M Stage 1: split gate dot product across (M, 8 * HC) CTAs of 32 threads.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(32) void hc_combine_norm_gate_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16B
  constexpr uint32_t kSplit = 8;
  constexpr uint32_t kRefThreads = 256;
  constexpr uint32_t kGateThreads = 32;
  constexpr uint32_t kVecLen = 8;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kRefThreads;

  const uint32_t m = blockIdx.x;
  const uint32_t split = blockIdx.y / kHcCount;
  const uint32_t c = blockIdx.y % kHcCount;
  const uint32_t ref_tid = split * kGateThreads + threadIdx.x;

  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto wc_ptr = static_cast<const Float*>(params.inject_weight) + static_cast<int64_t>(c) * kRowSize;

  PDLWaitPrimary<kUsePDL>();

  float sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    Storage n_vec, w_vec;
    n_vec.load(n_ptr, ref_tid + j * kRefThreads);
    w_vec.load(wc_ptr, ref_tid + j * kRefThreads);
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [nx, ny] = cast<fp32x2_t>(n_vec[i]);
      const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
      sum += nx * wx + ny * wy;
    }
  }
  sum = warp::reduce_sum(sum);
  if (threadIdx.x == 0) {
    params.partials[(static_cast<int64_t>(m) * kSplit + split) * kHcCount + c] = sum;
  }

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * Small-M Stage 2: 1 CTA per (token, branch) with 128 threads and 32B Blackwell vector loads
 * (16 BF16 elements/thread * 128 threads = 2048 elements = 1 full branch in ONE load!).
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(128) void hc_combine_norm_apply_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 8>;  // 16 elements, 32 bytes
  constexpr uint32_t kSplit = 8;
  constexpr uint32_t kNumThreads = kHiddenSize / 16;  // 128 for H=2048
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;  // 4
  static_assert(kHiddenSize == 2048, "Small apply kernel expects H == 2048");

  const uint32_t row = blockIdx.x / kHcCount;
  const uint32_t branch = blockIdx.x % kHcCount;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane = tid % kWarpThreads;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);

  const int64_t branch_off = (static_cast<int64_t>(row) * kHcCount + branch) * kHiddenSize;
  const auto r_ptr = pointer::offset<Float>(params.residual, branch_off);
  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(row) * kHiddenSize);
  const auto nw_ptr = pointer::offset<Float>(params.norm_weight, static_cast<int64_t>(branch) * kHiddenSize);
  const auto comb_ptr = pointer::offset<Float>(params.combined, branch_off);
  const auto norm_ptr = pointer::offset<Float>(params.normalized, branch_off);

  __shared__ float warp_sums[kWarpThreads];

  PDLWaitPrimary<kUsePDL>();

  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSplit; ++s) {
    total += params.partials[(static_cast<int64_t>(row) * kSplit + s) * kHcCount + branch];
  }
  const float gate = 2.0f / (1.0f + math::exp(-total / static_cast<float>(kHcCount)));

  const Storage r_vec = gmem.load(r_ptr, 0);
  const Storage y_vec = gmem.load(y_ptr, 0);
  const Storage nw_vec = gmem.load(nw_ptr, 0);

  Storage comb_vec;
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
    const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
    comb_vec[i] = cast<Float2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
    const auto [ox, oy] = cast<fp32x2_t>(comb_vec[i]);
    sum_sq += ox * ox + oy * oy;
  }
  gmem.store(comb_ptr, comb_vec, 0);

  sum_sq = warp::reduce_sum(sum_sq);
  if (lane == 0) warp_sums[warp_id] = sum_sq;
  __syncthreads();
  if (warp_id == 0) {
    const float local_s = lane < kNumWarps ? warp_sums[lane] : 0.0f;
    const float tot_s = warp::reduce_sum(local_s);
    warp_sums[lane] = math::rsqrt(tot_s / static_cast<float>(kHiddenSize) + params.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[warp_id];

  Storage norm_vec;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [ox, oy] = cast<fp32x2_t>(comb_vec[i]);
    const auto [wx, wy] = cast<fp32x2_t>(nw_vec[i]);
    norm_vec[i] = cast<Float2>(fp32x2_t{ox * inv_rms * (1.0f + wx), oy * inv_rms * (1.0f + wy)});
  }
  gmem.store(norm_ptr, norm_vec, 0);

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * Small-M Stage 2 (combine-only, no norm): 1 CTA per (token, branch), 128 threads, 32B loads.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(128) void hc_combine_only_apply_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 8>;  // 16 elements, 32 bytes
  constexpr uint32_t kSplit = 8;
  constexpr uint32_t kNumThreads = kHiddenSize / 16;  // 128 for H=2048
  static_assert(kHiddenSize == 2048, "Small apply kernel expects H == 2048");

  const uint32_t row = blockIdx.x / kHcCount;
  const uint32_t branch = blockIdx.x % kHcCount;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);

  const int64_t branch_off = (static_cast<int64_t>(row) * kHcCount + branch) * kHiddenSize;
  const auto r_ptr = pointer::offset<Float>(params.residual, branch_off);
  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(row) * kHiddenSize);
  const auto comb_ptr = pointer::offset<Float>(params.combined, branch_off);

  PDLWaitPrimary<kUsePDL>();

  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSplit; ++s) {
    total += params.partials[(static_cast<int64_t>(row) * kSplit + s) * kHcCount + branch];
  }
  const float gate = 2.0f / (1.0f + math::exp(-total / static_cast<float>(kHcCount)));

  const Storage r_vec = gmem.load(r_ptr, 0);
  const Storage y_vec = gmem.load(y_ptr, 0);

  Storage comb_vec;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
    const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
    comb_vec[i] = cast<Float2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
  }
  gmem.store(comb_ptr, comb_vec, 0);

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineNormKernel {
  static_assert(sizeof(DType) == 2, "HcCombineNorm only supports 2-byte dtypes");
  static_assert(kHiddenSize == 2048 && kHcCount == 4, "Specialized for HC=4, H=2048");

  static void run_large(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(dev).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(dev)
        .verify(residual)
        .verify(normed_residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(dev).verify(inject_weight);
    TensorMatcher({kHcCount * kHiddenSize}).with_dtype<DType>().with_device(dev).verify(norm_weight);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    if (num_tokens == 0) return;
    const HcCombineNormParams params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .combined = combined.data_ptr(),
        .normalized = normalized.data_ptr(),
        .partials = nullptr,
        .eps = eps,
    };
    LaunchKernel(num_tokens, 256, dev.unwrap())
        .enable_pdl(kUsePDL)(hc_combine_norm_large_kernel<kHcCount, kHiddenSize, kUsePDL, DType>, params);
  }

  static void run_split(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView normalized,
      const tvm::ffi::TensorView partials,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(dev).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(dev)
        .verify(residual)
        .verify(normed_residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(dev).verify(inject_weight);
    TensorMatcher({kHcCount * kHiddenSize}).with_dtype<DType>().with_device(dev).verify(norm_weight);
    auto pr = SymbolicSize{"part_rows"};
    TensorMatcher({pr, 8, kHcCount}).with_dtype<fp32_t>().with_device(dev).verify(partials);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    if (num_tokens == 0) return;
    const HcCombineNormParams params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .combined = combined.data_ptr(),
        .normalized = normalized.data_ptr(),
        .partials = static_cast<float*>(partials.data_ptr()),
        .eps = eps,
    };
    LaunchKernel(dim3(num_tokens, 8 * kHcCount, 1), 32, dev.unwrap())
        .enable_pdl(kUsePDL)(hc_combine_norm_gate_kernel<kHcCount, kHiddenSize, kUsePDL, DType>, params);
    LaunchKernel(num_tokens * static_cast<uint32_t>(kHcCount), 128, dev.unwrap())
        .enable_pdl(kUsePDL)(hc_combine_norm_apply_kernel<kHcCount, kHiddenSize, kUsePDL, DType>, params);
  }

  static void run_split_only(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView partials) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(dev).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(dev)
        .verify(residual)
        .verify(normed_residual)
        .verify(combined);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(dev).verify(inject_weight);
    auto pr = SymbolicSize{"part_rows"};
    TensorMatcher({pr, 8, kHcCount}).with_dtype<fp32_t>().with_device(dev).verify(partials);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    if (num_tokens == 0) return;
    const HcCombineNormParams params{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = nullptr,
        .combined = combined.data_ptr(),
        .normalized = nullptr,
        .partials = static_cast<float*>(partials.data_ptr()),
        .eps = 0.0f,
    };
    LaunchKernel(dim3(num_tokens, 8 * kHcCount, 1), 32, dev.unwrap())
        .enable_pdl(kUsePDL)(hc_combine_norm_gate_kernel<kHcCount, kHiddenSize, kUsePDL, DType>, params);
    LaunchKernel(num_tokens * static_cast<uint32_t>(kHcCount), 128, dev.unwrap())
        .enable_pdl(kUsePDL)(hc_combine_only_apply_kernel<kHcCount, kHiddenSize, kUsePDL, DType>, params);
  }
};

}  // namespace sglang
