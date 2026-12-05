"""Per-channel FP8 W8A16 (decode) / FP8 W8A8 (prefill) linear helper for SM120."""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch import nn

_USE_SM120_PTX_W8A16 = os.environ.get("SGLANG_QWEN4_SM120_W8A16_GEMV", "1") == "1"
_USE_SM120_PTX_W8A16_WIDE = os.environ.get("SGLANG_QWEN4_SM120_W8A16_WIDE", "1") == "1"


@triton.jit
def _vega_w8a16_gemv_kernel(
    X,
    W,
    S,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0.0,
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(x, w)
    sc = tl.load(S + cols, cols < N, other=1.0).to(tl.float32)
    acc = acc * sc[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(tl.bfloat16),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _vega_w8a16_sk_kernel(
    X,
    W,
    S,
    P,
    M,
    N,
    K,
    SX,
    SW,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    k_per = tl.cdiv(tl.cdiv(K, SPLIT_K), BK) * BK
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)
    for k0 in range(k_start, k_end, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0.0,
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(x, w)
    sc = tl.load(S + cols, cols < N, other=1.0).to(tl.float32)
    acc = acc * sc[None, :]
    base = (
        pid_k.to(tl.int64) * (M * N)
        + rows[:, None].to(tl.int64) * N
        + cols[None, :]
    )
    tl.store(P + base, acc, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _vega_sk_reduce_kernel(
    P,
    Y,
    M,
    N,
    SY,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    acc = tl.zeros((MP, BN), tl.float32)
    mn = M * N
    row_off = rows[:, None].to(tl.int64) * N + cols[None, :]
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * mn + row_off, mask, other=0.0)
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc.to(tl.bfloat16), mask)


def quantize_fp8_per_channel(
    weight: torch.Tensor, chunk_rows: int = 16384
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    w_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    sc = torch.empty((n,), dtype=torch.float32, device=weight.device)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        c = weight[start:end].float()
        s = (c.abs().amax(dim=1) / 448.0).clamp(min=1e-12)
        sc[start:end] = s
        w_fp8[start:end] = (c / s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_fp8, sc


def vega_w8a16_forward(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sc: torch.Tensor,
    *,
    use_w8a8_prefill: bool = False,
    l2_policy: int = 0,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w_fp8.shape[0]
    if m == 0:
        return torch.empty((*lead, n), dtype=torch.bfloat16, device=x.device)
    if (
        m <= 16
        and _USE_SM120_PTX_W8A16
        and (_USE_SM120_PTX_W8A16_WIDE or n <= 8192)
        and (k % 128 == 0)
        and (n % 16 == 0)
    ):
        from sglang.kernels.ops.gemm.sm120_w8a16_gemv import sm120_w8a16_gemv

        eff_l2 = l2_policy if l2_policy != 0 else (1 if n >= 65536 else 0)
        return sm120_w8a16_gemv(x2, w_fp8, sc, block128=False, l2_policy=eff_l2).view(*lead, n)
    if m <= 64:
        mp = max(16, triton.next_power_of_2(m))
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if n <= 2304 and k >= 4096:
            sk = 4
            p = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
            _vega_w8a16_sk_kernel[(triton.cdiv(n, 32), sk)](
                x2,
                w_fp8,
                sc,
                p,
                m,
                n,
                k,
                x2.stride(0),
                w_fp8.stride(0),
                BN=32,
                BK=256,
                MP=mp,
                SPLIT_K=sk,
                num_warps=4,
                num_stages=3,
            )
            _vega_sk_reduce_kernel[(triton.cdiv(n, 64),)](
                p, y, m, n, y.stride(0), SPLIT_K=sk, BN=64, MP=mp, num_warps=4
            )
        else:
            bn = 64 if n >= 13824 else 32
            _vega_w8a16_gemv_kernel[(triton.cdiv(n, bn),)](
                x2,
                w_fp8,
                sc,
                y,
                m,
                n,
                k,
                x2.stride(0),
                w_fp8.stride(0),
                y.stride(0),
                BN=bn,
                BK=256,
                MP=mp,
                num_warps=4,
                num_stages=3,
            )
        return y.view(*lead, n)
    if (k % 16 == 0) and (n % 16 == 0):
        from sgl_kernel import fp8_scaled_mm
        from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

        xq, xsc = scaled_fp8_quant(x2, use_per_token_if_dynamic=True)
        out = fp8_scaled_mm(xq, w_fp8.t(), xsc, sc.view(1, -1), torch.bfloat16)
        return out.view(*lead, n)
    w_bf16 = w_fp8.to(torch.bfloat16) * sc.to(torch.bfloat16)[:, None]
    return torch.matmul(x2, w_bf16.T).view(*lead, n)


class VegaFP8Linear(nn.Module):
    """Drop-in per-channel FP8 W8A16 (decode) + optional W8A8 (prefill) linear."""

    def __init__(
        self,
        mod: nn.Module,
        *,
        returns_tuple: bool = True,
        use_w8a8_prefill: bool = False,
    ):
        super().__init__()
        w = mod.weight.data
        self.in_features = int(w.shape[1])
        self.out_features = int(w.shape[0])
        self.input_size = self.in_features
        self.output_size = self.out_features
        self.returns_tuple = returns_tuple
        self.use_w8a8_prefill = use_w8a8_prefill
        self.quant_method = None
        bias = getattr(mod, "bias", None)
        self.register_buffer("bias", bias.data.clone() if bias is not None else None)
        w_fp8, sc = quantize_fp8_per_channel(w)
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("weight_scale", sc)

    def forward(self, x: torch.Tensor):
        out = vega_w8a16_forward(
            x,
            self.weight_fp8,
            self.weight_scale,
            use_w8a8_prefill=self.use_w8a8_prefill,
        )
        if self.bias is not None:
            out = out + self.bias
        if self.returns_tuple:
            return out, None
        return out


class VegaFp8LmHeadQuantMethod:
    """Per-channel FP8 W8A16 (M<=64) / W8A8 (M>64) quant_method for ParallelLMHead (TP=1)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = vega_w8a16_forward(
            x,
            layer.weight,
            layer.weight_scale,
            use_w8a8_prefill=True,
            l2_policy=1,
        )
        if bias is not None:
            out = out + bias
        return out


@triton.jit
def _vega_b128_w8a16_gemv_kernel(
    X,
    W,
    S,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    SS_N,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    nb = (pid * BN) // 128
    acc = tl.zeros((MP, BN), tl.float32)
    for kb in range(0, K // 128):
        k0 = kb * 128
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0.0,
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        s = tl.load(S + nb * SS_N + kb).to(tl.float32)
        acc += tl.dot(x, w) * s
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(tl.bfloat16),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _vega_b128_w8a16_sk_kernel(
    X,
    W,
    S,
    P,
    M,
    N,
    K,
    SX,
    SW,
    SS_N,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    nb = (pid_n * BN) // 128
    acc = tl.zeros((MP, BN), tl.float32)
    num_kb = K // 128
    kb_per = tl.cdiv(num_kb, SPLIT_K)
    kb_start = pid_k * kb_per
    kb_end = tl.minimum(kb_start + kb_per, num_kb)
    for kb in range(kb_start, kb_end):
        k0 = kb * 128
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0.0,
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        s = tl.load(S + nb * SS_N + kb).to(tl.float32)
        acc += tl.dot(x, w) * s
    base = (
        pid_k.to(tl.int64) * (M * N)
        + rows[:, None].to(tl.int64) * N
        + cols[None, :]
    )
    tl.store(P + base, acc, (rows[:, None] < M) & (cols[None, :] < N))


def quantize_fp8_block128(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    assert n % 128 == 0 and k % 128 == 0
    wb = weight.float().view(n // 128, 128, k // 128, 128)
    sc = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)  # [N//128, K//128]
    wq = (wb / sc[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(n, k).contiguous()
    sc_t = sc.t().contiguous()  # [K//128, N//128] for fp8_blockwise_scaled_mm
    return wq, sc.contiguous(), sc_t


class VegaBlock128FP8Linear(nn.Module):
    """Block-128x128 FP8 linear: W8A16 GEMV for decode (M<=64), block-128 W8A8 for prefill (M>64)."""

    def __init__(self, mod: nn.Module, *, returns_tuple: bool = True):
        super().__init__()
        w = mod.weight.data
        self.in_features = int(w.shape[1])
        self.out_features = int(w.shape[0])
        self.input_size = self.in_features
        self.output_size = self.out_features
        self.returns_tuple = returns_tuple
        self.quant_method = None
        bias = getattr(mod, "bias", None)
        self.register_buffer("bias", bias.data.clone() if bias is not None else None)
        w_fp8, sc, sc_t = quantize_fp8_block128(w)
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("weight_scale", sc)
        self.register_buffer("weight_scale_t", sc_t)

    def forward(self, x: torch.Tensor):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        m, k = x2.shape
        n = self.out_features
        if m == 0:
            out = torch.empty((*lead, n), dtype=torch.bfloat16, device=x.device)
        elif (
            m <= 16
            and _USE_SM120_PTX_W8A16
            and (n <= 12288)
            and (k % 128 == 0)
            and (n % 16 == 0)
        ):
            from sglang.kernels.ops.gemm.sm120_w8a16_gemv import sm120_w8a16_gemv

            eff_l2 = 1 if n >= 4096 else 0
            out = sm120_w8a16_gemv(
                x2, self.weight_fp8, self.weight_scale, block128=True, l2_policy=eff_l2
            ).view(*lead, n)
        elif m <= 64:
            mp = max(16, triton.next_power_of_2(m))
            y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if n <= 2304 and k >= 4096:
                sk = 8
                p = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
                _vega_b128_w8a16_sk_kernel[(triton.cdiv(n, 32), sk)](
                    x2,
                    self.weight_fp8,
                    self.weight_scale,
                    p,
                    m,
                    n,
                    k,
                    x2.stride(0),
                    self.weight_fp8.stride(0),
                    self.weight_scale.stride(0),
                    BN=32,
                    BK=128,
                    MP=mp,
                    SPLIT_K=sk,
                    num_warps=4,
                    num_stages=3,
                )
                _vega_sk_reduce_kernel[(triton.cdiv(n, 64),)](
                    p, y, m, n, y.stride(0), SPLIT_K=sk, BN=64, MP=mp, num_warps=4
                )
            else:
                bn = 32
                _vega_b128_w8a16_gemv_kernel[(triton.cdiv(n, bn),)](
                    x2,
                    self.weight_fp8,
                    self.weight_scale,
                    y,
                    m,
                    n,
                    k,
                    x2.stride(0),
                    self.weight_fp8.stride(0),
                    y.stride(0),
                    self.weight_scale.stride(0),
                    BN=bn,
                    BK=128,
                    MP=mp,
                    num_warps=4,
                    num_stages=3,
                )
            out = y.view(*lead, n)
        else:
            from sglang.kernels.ops.gemm.fp8_blockwise_gemm import (
                fp8_blockwise_scaled_mm,
            )
            from sglang.kernels.ops.quantization.fp8_kernel import (
                per_token_group_quant_fp8,
            )

            xq, xsc = per_token_group_quant_fp8(x2, 128, column_major_scales=True)
            out = fp8_blockwise_scaled_mm(
                xq, self.weight_fp8.t(), xsc, self.weight_scale.t(), torch.bfloat16
            ).view(*lead, n)
        if self.bias is not None:
            out = out + self.bias
        if self.returns_tuple:
            return out, None
        return out
