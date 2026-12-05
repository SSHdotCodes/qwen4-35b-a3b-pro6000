from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _supp_fp8_module():
    return load_jit(
        "sm120_dflash_supp_fp8_v2",
        cuda_files=["speculative/sm120_dflash_supp.cuh"],
        cuda_wrappers=[("run", "sglang::sm120_dflash_supp::Sm120DflashSuppFp8::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _supp_bf16_module():
    return load_jit(
        "sm120_dflash_supp_bf16_v2",
        cuda_files=["speculative/sm120_dflash_supp.cuh"],
        cuda_wrappers=[("run", "sglang::sm120_dflash_supp::Sm120DflashSuppBf16::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_dflash_score_merge_supp_fp8(
    x: torch.Tensor,
    lm_codes: torch.Tensor,
    lm_scales: torch.Tensor,
    supp_ids: torch.Tensor,
    supp_count: torch.Tensor,
    main_vals: torch.Tensor,
    main_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, top_k = main_vals.shape
    dev = x.device
    out_vals = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=dev)
    if rows == 0:
        return out_ids, out_vals
    supp_logits = torch.empty((rows, 512), dtype=torch.float32, device=dev)
    _supp_fp8_module().run(
        x.contiguous(),
        lm_codes.view(torch.uint8),
        lm_scales.float(),
        supp_ids,
        supp_count,
        main_vals.to(torch.bfloat16).contiguous(),
        main_ids.to(torch.int64).contiguous(),
        supp_logits,
        out_vals,
        out_ids,
    )
    return out_ids, out_vals


def sm120_dflash_score_merge_supp_bf16(
    x: torch.Tensor,
    lm_weight: torch.Tensor,
    supp_ids: torch.Tensor,
    supp_count: torch.Tensor,
    main_vals: torch.Tensor,
    main_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, top_k = main_vals.shape
    dev = x.device
    out_vals = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=dev)
    if rows == 0:
        return out_ids, out_vals
    supp_logits = torch.empty((rows, 512), dtype=torch.float32, device=dev)
    _supp_bf16_module().run(
        x.contiguous(),
        lm_weight,
        supp_ids,
        supp_count,
        main_vals.to(torch.bfloat16).contiguous(),
        main_ids.to(torch.int64).contiguous(),
        supp_logits,
        out_vals,
        out_ids,
    )
    return out_ids, out_vals
