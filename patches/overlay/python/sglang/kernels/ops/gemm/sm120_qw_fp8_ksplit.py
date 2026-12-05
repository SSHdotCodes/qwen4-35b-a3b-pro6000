from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _ksplit_module(
    block128: bool, k_warps: int, tile_tokens: int, stages: int, l2_policy: int
):
    args = make_cpp_args(block128, k_warps, tile_tokens, stages, l2_policy)
    return load_jit(
        "sm120_qw_fp8_ksplit",
        *args,
        cuda_files=["gemm/sm120_qw_fp8_ksplit.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_qw_fp8::Sm120QwFp8KSplit<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _simt8_module(
    block128: bool, row_warps: int, rows_per_warp: int, k_split: int, l2_policy: int
):
    args = make_cpp_args(block128, row_warps, rows_per_warp, k_split, l2_policy)
    return load_jit(
        "sm120_qw_fp8_simt8",
        *args,
        cuda_files=["gemm/sm120_qw_fp8_ksplit.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_qw_fp8::Sm120QwFp8Simt8<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_qw_fp8_ksplit(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    block128: bool = False,
    k_warps: int = 8,
    stages: int = 2,
    l2_policy: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = x.shape
    n = w_fp8.shape[0]
    tile_tokens = 8 if m <= 8 else 16
    if tile_tokens == 16 and stages > 1:
        stages = 1
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    mod = _ksplit_module(block128, k_warps, tile_tokens, stages, l2_policy)
    mod.run(x, w_fp8.view(torch.uint8), scale.contiguous(), out)
    return out


def sm120_qw_fp8_simt8(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    block128: bool = False,
    row_warps: int = 2,
    rows_per_warp: int = 2,
    k_split: int = 1,
    l2_policy: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = x.shape
    n = w_fp8.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    mod = _simt8_module(block128, row_warps, rows_per_warp, k_split, l2_policy)
    mod.run(x, w_fp8.view(torch.uint8), scale.contiguous(), out)
    return out
