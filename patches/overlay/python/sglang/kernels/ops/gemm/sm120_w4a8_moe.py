from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@triton.jit
def _silu_mul_per_tok_fp8_kernel(
    C1,
    Z_FP8,
    Z_SCALE,
    N_HALF: tl.constexpr,
    UP_FIRST: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N_HALF
    base = row.to(tl.int64) * (2 * N_HALF)
    if UP_FIRST:
        u = tl.load(C1 + base + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(C1 + base + N_HALF + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        g = tl.load(C1 + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(C1 + base + N_HALF + cols, mask=mask, other=0.0).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(act), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(act / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Z_FP8 + row.to(tl.int64) * N_HALF + cols, q, mask=mask)
    tl.store(Z_SCALE + row, scale)


def _fused_silu_mul_fp8(
    c1: torch.Tensor, n_half: int, up_first: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    total_routes = c1.shape[0]
    z_fp8 = torch.empty((total_routes, n_half), dtype=torch.float8_e4m3fn, device=c1.device)
    z_scale = torch.empty((total_routes,), dtype=torch.float32, device=c1.device)
    block_n = triton.next_power_of_2(n_half)
    _silu_mul_per_tok_fp8_kernel[(total_routes,)](
        c1,
        z_fp8,
        z_scale,
        N_HALF=n_half,
        UP_FIRST=up_first,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return z_fp8, z_scale


@cache_once
def _qw_nvfp4_decode_module(
    h: int, inter: int, topk: int, up_first: bool = True, pdl: bool = True
):
    args = make_cpp_args(h, inter, topk, up_first, pdl)
    return load_jit(
        "sm120_qw_nvfp4_moe_decode",
        *args,
        cuda_files=["gemm/sm120_qw_nvfp4_moe_decode.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::sm120_qw_nvfp4_moe_decode::Sm120QwNvfp4MoeDecode<{args}>::run")
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _w4a16_decode_module(
    n_half: int,
    k1: int,
    n2: int,
    k2: int,
    topk: int,
    up_first: bool = True,
    pdl: bool = True,
    linear_scales: bool = False,
):
    args = make_cpp_args(n_half, k1, n2, k2, topk, up_first, pdl, linear_scales)
    return load_jit(
        "sm120_nvfp4_w4a16_moe_swiglu_mma",
        *args,
        cuda_files=["gemm/sm120_nvfp4_w4a16_moe_swiglu_mma.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::nvfp4_w4a16_swiglu_mma::Sm120Nvfp4W4A16MoeSwigluMma<{args}>::run")
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _w4a8_prefill_module(is_fc2: bool, topk: int, linear_scales: bool = False):
    args = make_cpp_args(is_fc2, topk, linear_scales)
    return load_jit(
        "sm120_w4a8_moe_prefill",
        *args,
        cuda_files=["gemm/sm120_w4a8_moe_prefill.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::sm120_w4a8_moe_prefill::Sm120W4A8MoePrefill<{args}>::run")
        ],
        extra_cuda_cflags=["-O3"],
    )


def sm120_w4a8_moe_forward(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w13_s2: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    w2_s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    up_first: bool = True,
    linear_scales: bool = False,
    w13_s2_up: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM120 native W4A8/W4A16 NVFP4 MoE forward:
    - 1 <= M <= 8 (linear scales): 2-kernel qwengine-style BF16 NVFP4 decode + L2::evict_first + PDL
    - 1 <= M <= 64: Grouped-N8 PTX W4A16 SwiGLU MMA (lossless FP16 act, zero quant overhead)
    - M > 64:       Aligned-block-64 PTX W4A8 FP8 Tensor Core Grouped GEMM (m16n8k32.e4m3)
    """
    m, k1 = x.shape
    num_experts = w13.shape[0]
    n_half = w13.shape[1] // 2
    n2 = w2.shape[1]
    k2 = w2.shape[2] * 2
    topk = topk_ids.shape[1]

    if out is None:
        out = torch.empty((m, n2), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out

    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    if not x.is_contiguous():
        x = x.contiguous()

    # Fast 2-kernel decode path (default M <= 2, configurable via SGLANG_QWEN4_QW_MOE_MAX_M):
    # native BF16 MMA, L2::evict_first, PDL W2 prefetch (1.85x faster at M=1; grouped MMA wins at M=4..8 on 188 SMs).
    import os as _os

    qw_max_m = int(_os.environ.get("SGLANG_QWEN4_QW_MOE_MAX_M", "8"))
    if (
        linear_scales
        and m <= qw_max_m
        and m <= 8
        and topk == 8
        and k1 == n2
        and n_half == k2
        and k1 % 512 == 0
        and n_half % 128 == 0
    ):
        g1_gate = w13_s2.float().view(-1)
        g1_up = w13_s2_up.float().view(-1) if w13_s2_up is not None else g1_gate
        mod = _qw_nvfp4_decode_module(k1, n_half, topk, up_first=up_first, pdl=True)
        act_buf = torch.empty((m * topk, n_half), dtype=torch.bfloat16, device=x.device)
        mod.run(
            x,
            w13.view(torch.uint8),
            s13.view(torch.uint8),
            g1_gate,
            g1_up,
            w2.view(torch.uint8),
            s2.view(torch.uint8),
            w2_s2.float().view(-1),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.float().contiguous(),
            act_buf,
            out,
        )
        return out

    # Small-batch path (9 <= M <= 64, or fallback): lossless FP16 activations + bit-exact NVFP4 dequant.
    if (
        m <= 64
        and m * topk <= 512
        and num_experts <= 512
        and n_half % 64 == 0
        and k1 % 256 == 0
        and n2 % 64 == 0
        and k2 % 256 == 0
    ):
        total_routes = m * topk
        max_tiles = min(total_routes, num_experts + total_routes // 8)
        mod = _w4a16_decode_module(
            n_half, k1, n2, k2, topk, up_first=up_first, pdl=True, linear_scales=linear_scales
        )
        z_f16 = torch.empty((total_routes, n_half), dtype=torch.float16, device=x.device)
        partial = torch.empty((total_routes, n2), dtype=torch.bfloat16, device=x.device)
        tile_meta = torch.empty(max_tiles * 10 + 1, dtype=torch.int32, device=x.device)
        mod.run(
            x,
            w13.view(torch.uint8),
            s13.view(torch.uint8).view(-1),
            w2.view(torch.uint8),
            s2.view(torch.uint8).view(-1),
            w13_s2.float().view(-1),
            w2_s2.float().view(-1),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.float().contiguous(),
            z_f16,
            partial,
            tile_meta,
            out,
        )
        return out

    # Prefill path (M > 64): dynamic per-token FP8 activations x NVFP4 weights on SM120 FP8 Tensor Cores.
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import moe_sum_reduce_triton
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    total_routes = m * topk
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, 128, num_experts
    )

    x_fp8, x_scale = scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    x_scale = x_scale.view(-1).contiguous()

    c1 = torch.empty((total_routes, 2 * n_half), dtype=torch.bfloat16, device=x.device)
    dummy_tw = topk_weights.float().view(-1).contiguous()

    mod1 = _w4a8_prefill_module(False, topk, linear_scales=linear_scales)
    mod1.run(
        x_fp8.view(torch.uint8),
        x_scale,
        w13.view(torch.uint8),
        s13.view(torch.uint8).view(-1),
        w13_s2.float().view(-1),
        dummy_tw,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        c1,
        out,
        total_routes,
    )

    z_fp8, z_scale = _fused_silu_mul_fp8(c1, n_half, up_first)

    out_f32 = torch.zeros((m, n2), dtype=torch.float32, device=x.device)
    mod2 = _w4a8_prefill_module(True, topk, linear_scales=linear_scales)
    mod2.run(
        z_fp8.view(torch.uint8),
        z_scale,
        w2.view(torch.uint8),
        s2.view(torch.uint8).view(-1),
        w2_s2.float().view(-1),
        dummy_tw,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        out_f32,
        out,
        total_routes,
    )
    return out
