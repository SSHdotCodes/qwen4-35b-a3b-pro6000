from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _bf16_gemv_module(k_warps: int, m_tiles: int, split_k: int, pdl: bool = True):
    args = make_cpp_args(k_warps, m_tiles, split_k, pdl)
    return load_jit(
        "sm120_bf16_gemv",
        *args,
        cuda_files=["gemm/sm120_bf16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_bf16_gemv::Sm120Bf16Gemv<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_bf16_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    k_warps: int | None = None,
    split_k: int | None = None,
) -> torch.Tensor:
    """Lossless PDL SM120 PTX BF16 GEMV for 1 <= M <= 16, K % 64 == 0, N % 16 == 0."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w.shape[0]
    if (
        0 < m <= 8
        and n <= 640
        and (k % 256 == 0)
        and k_warps is None
        and split_k is None
    ):
        return sm120_qw_bf16_gemv(x, w, out=out)
    m_tiles = 1 if m <= 8 else 2

    if k_warps is None or split_k is None:
        if n <= 128:
            k_warps, split_k = 4, 8
        elif n <= 512:
            k_warps, split_k = 4, 4
        elif n <= 1024:
            k_warps, split_k = 4, 8
        else:
            k_warps, split_k = 4, 1

    mod = _bf16_gemv_module(k_warps, m_tiles, split_k, True)
    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    else:
        out_2d = out.view(m, n)
    if split_k > 1:
        p = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    else:
        p = torch.empty((1,), dtype=torch.float32, device=x.device)
    mod.run(x2, w, out_2d, p)
    return out_2d.view(*lead, n) if out is None else out


@cache_once
def _qw_bf16_module(max_m: int, rows_per_warp: int, row_warps: int, k_split: int):
    args = make_cpp_args(max_m, rows_per_warp, row_warps, k_split)
    return load_jit(
        "sm120_qw_bf16_gemv",
        *args,
        cuda_files=["gemm/sm120_qw_bf16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_qw_bf16::Sm120QwBf16Gemv<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_qw_bf16_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel intra-CTA K-split BF16 GEMV (ZERO sk_reduce!) for 1 <= M <= 8."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w.shape[0]
    max_m = 2 if m <= 2 else 8
    if n <= 128:
        rows_per_warp, row_warps, k_split = 1, 1, 8
    elif n <= 640:
        rows_per_warp, row_warps, k_split = 2, 1, 8
    else:
        rows_per_warp, row_warps, k_split = 2, 2, 2
    if k < k_split * 256:
        k_split = max(1, k // 256)
    mod = _qw_bf16_module(max_m, rows_per_warp, row_warps, k_split)
    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    else:
        out_2d = out.view(m, n)
    mod.run(x2, w, out_2d)
    return out_2d.view(*lead, n) if out is None else out

