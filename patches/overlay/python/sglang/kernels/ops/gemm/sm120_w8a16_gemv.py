from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _w8a16_module(
    block128: bool,
    n_warps: int,
    k_warps: int,
    m_tiles: int,
    split_k: int,
    l2_policy: int = 0,
):
    args = make_cpp_args(block128, n_warps, k_warps, m_tiles, split_k, l2_policy)
    return load_jit(
        "sm120_w8a16_gemv_pdl",
        *args,
        cuda_files=["gemm/sm120_w8a16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_w8a16_gemv::Sm120W8A16Gemv<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_w8a16_gemv(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    block128: bool = False,
    out: torch.Tensor | None = None,
    l2_policy: int = 0,
) -> torch.Tensor:
    """PDL-enabled SM120 PTX W8A16 FP8 GEMV for 1 <= M <= 16, K % 128 == 0, N % 16 == 0."""
    m, k = x.shape
    n = w_fp8.shape[0]
    # Single-kernel intra-CTA K-split BF16-MMA (ZERO sk_reduce!) beats old split-K on every
    # Qwen4 shape except [2048, 4096] (where cross-CTA split_k=2 fills all 188 SMs).
    if (
        0 < m <= 16
        and (n % 16 == 0)
        and (k % 256 == 0)
        and not (n == 2048 and k == 4096)
    ):
        from sglang.kernels.ops.gemm.sm120_qw_fp8_ksplit import sm120_qw_fp8_ksplit

        if (k == 512) or (9216 <= n <= 12288 and k == 2048):
            kw = 4
        elif k % 512 == 0:
            kw = 8
        else:
            kw = 4
        stages = 2 if m <= 8 else 1
        return sm120_qw_fp8_ksplit(
            x,
            w_fp8,
            scale,
            block128=block128,
            k_warps=kw,
            stages=stages,
            l2_policy=l2_policy,
            out=out,
        )

    m_tiles = 1 if m <= 8 else 2

    if n > 16384:
        n_warps, k_warps, split_k = 4, 1, 1
    elif n >= 10240:
        n_warps, k_warps, split_k = 1, 2, 1
    elif n >= 9216:
        n_warps, k_warps, split_k = 2, 1, 1
    elif n <= 3072 and k >= 4096:
        n_warps, k_warps, split_k = 1, 4, 2
    else:
        n_warps, k_warps, split_k = 1, 4, 1

    mod = _w8a16_module(block128, n_warps, k_warps, m_tiles, split_k, l2_policy)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split_k > 1:
        p = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    else:
        p = torch.empty((1,), dtype=torch.float32, device=x.device)

    mod.run(x, w_fp8.view(torch.uint8), scale.contiguous(), out, p)
    return out
