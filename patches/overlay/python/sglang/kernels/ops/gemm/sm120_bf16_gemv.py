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
