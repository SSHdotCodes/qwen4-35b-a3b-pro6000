from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_hc_combine_norm_module(
    hc_count: int, hidden_size: int, dtype: torch.dtype
) -> Module:
    args = make_cpp_args(hc_count, hidden_size, is_arch_support_pdl(), dtype)
    return load_jit(
        "hc_combine_norm_v2",
        *args,
        cuda_files=["elementwise/hc_combine_norm.cuh"],
        cuda_wrappers=[
            ("run_large", f"sglang::HcCombineNormKernel<{args}>::run_large"),
            ("run_split", f"sglang::HcCombineNormKernel<{args}>::run_split"),
            ("run_split_only", f"sglang::HcCombineNormKernel<{args}>::run_split_only"),
        ],
    )


_partials_cache = {}


def _get_partials(device: torch.device, rows: int, hc_count: int) -> torch.Tensor:
    key = (device, hc_count)
    buf = _partials_cache.get(key)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 64), 8, hc_count), dtype=torch.float32, device=device)
        _partials_cache[key] = buf
    return buf


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    combined: Optional[torch.Tensor] = None,
    normalized: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    y = block_output.reshape(-1, hidden_size)
    r = residual.reshape(-1, hc_count * hidden_size)
    n = normed_residual.reshape(-1, hc_count * hidden_size)
    if combined is None:
        combined = torch.empty_like(r)
    else:
        combined = combined.reshape(-1, hc_count * hidden_size)
    if normalized is None:
        normalized = torch.empty_like(r)
    else:
        normalized = normalized.reshape(-1, hc_count * hidden_size)

    rows = r.shape[0]
    module = _jit_hc_combine_norm_module(hc_count, hidden_size, r.dtype)
    if rows <= 64:
        partials = _get_partials(r.device, rows, hc_count)[:rows]
        module.run_split(y, r, n, inject_weight, norm_weight, combined, normalized, partials, eps)
    else:
        module.run_large(y, r, n, inject_weight, norm_weight, combined, normalized, eps)
    return combined.reshape(residual.shape), normalized.reshape(residual.shape)


def hc_combine_split_2048(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    combined: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    y = block_output.reshape(-1, hidden_size)
    r = residual.reshape(-1, hc_count * hidden_size)
    n = normed_residual.reshape(-1, hc_count * hidden_size)
    if combined is None:
        combined = torch.empty_like(r)
    else:
        combined = combined.reshape(-1, hc_count * hidden_size)
    rows = r.shape[0]
    partials = _get_partials(r.device, rows, hc_count)[:rows]
    module = _jit_hc_combine_norm_module(hc_count, hidden_size, r.dtype)
    module.run_split_only(y, r, n, inject_weight, combined, partials)
    return combined.reshape(residual.shape)
