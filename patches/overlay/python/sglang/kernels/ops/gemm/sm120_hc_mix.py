from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _hc_mix_bf16_module(
    hc: int, lowrank: int, k_warps: int, m_tiles: int, split_k: int, pdl: bool = True
):
    args = make_cpp_args(hc, lowrank, k_warps, m_tiles, split_k, pdl)
    return load_jit(
        "sm120_hc_mix_bf16",
        *args,
        cuda_files=["gemm/sm120_hc_mix.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_hc_mix::Sm120HcMixBf16<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _hc_mix_fp8_module(
    hc: int, lowrank: int, k_warps: int, m_tiles: int, split_k: int, pdl: bool = True
):
    args = make_cpp_args(hc, lowrank, k_warps, m_tiles, split_k, pdl)
    return load_jit(
        "sm120_hc_mix_fp8",
        *args,
        cuda_files=["gemm/sm120_hc_mix.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_hc_mix::Sm120HcMixFp8<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_hc_mix_bf16(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    *,
    k_warps: int = 4,
    split_k: int = 16,
) -> torch.Tensor:
    m, k = x.shape
    lowrank = w_down.shape[0]
    m_tiles = 1 if m <= 8 else 2
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    p = torch.empty((split_k, m, lowrank), dtype=torch.float32, device=x.device)
    mod = _hc_mix_bf16_module(hc, lowrank, k_warps, m_tiles, split_k, True)
    mod.run(x, w_down, w_up, p, out)
    return out


def sm120_hc_mix_fp8(
    x: torch.Tensor,
    w_down_fp8: torch.Tensor,
    s_down: torch.Tensor,
    w_up_fp8: torch.Tensor,
    s_up: torch.Tensor,
    hc: int,
    hs: int,
    *,
    k_warps: int = 4,
    split_k: int = 16,
) -> torch.Tensor:
    m, k = x.shape
    lowrank = w_down_fp8.shape[0]
    m_tiles = 1 if m <= 8 else 2
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    p = torch.empty((split_k, m, lowrank), dtype=torch.float32, device=x.device)
    mod = _hc_mix_fp8_module(hc, lowrank, k_warps, m_tiles, split_k, True)
    mod.run(x, w_down_fp8.view(torch.uint8), s_down, w_up_fp8.view(torch.uint8), s_up, p, out)
    return out


@cache_once
def _qw_hc_mix_module(is_fp8: bool, pdl: bool = True):
    args = make_cpp_args(is_fp8, pdl)
    return load_jit(
        "sm120_qw_hc_mix_v5",
        *args,
        cuda_files=["gemm/sm120_qw_hc_mix.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_qw_hc_mix::Sm120QwHcMix<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_qw_hc_mix_fp8(
    x: torch.Tensor,
    w_down_fp8: torch.Tensor,
    s_down: torch.Tensor,
    w_up_fp8: torch.Tensor,
    s_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    m = x.shape[0]
    lowrank = w_down_fp8.shape[0]
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    r_buf = torch.empty((m, lowrank), dtype=torch.bfloat16, device=x.device)
    mod = _qw_hc_mix_module(True, True)
    mod.run(x, w_down_fp8.view(torch.uint8), s_down, w_up_fp8.view(torch.uint8), s_up, r_buf, out)
    return out


def sm120_qw_hc_mix_bf16(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    m = x.shape[0]
    lowrank = w_down.shape[0]
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    r_buf = torch.empty((m, lowrank), dtype=torch.bfloat16, device=x.device)
    dummy = torch.empty((1,), dtype=torch.float32, device=x.device)
    mod = _qw_hc_mix_module(False, True)
    mod.run(x, w_down, dummy, w_up, dummy, r_buf, out)
    return out

