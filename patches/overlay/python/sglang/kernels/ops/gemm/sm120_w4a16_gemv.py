from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

# E2M1 positive magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Midpoints between adjacent E2M1 levels: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def quantize_nvfp4_linear(
    weight: torch.Tensor,
    chunk_rows: int = 8192,
    fp8_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16/FP16 (or FP8 + per-channel scale) weight to linear block-16 NVFP4."""
    n, k = weight.shape
    assert k % 256 == 0, f"K must be multiple of 256, got {k}"
    dev = weight.device
    w_fp4 = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    s_e4m3 = torch.empty((n, k // 16), dtype=torch.uint8, device=dev)
    s2 = torch.empty((n,), dtype=torch.float32, device=dev)
    mids = torch.tensor(_E2M1_MIDPOINTS, dtype=torch.float32, device=dev)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        c = weight[start:end].float()
        if fp8_scale is not None:
            c = c * fp8_scale[start:end].float()[:, None]
        row_amax = c.abs().amax(dim=1)
        row_s2 = (row_amax / (448.0 * 6.0)).clamp(min=1e-12)
        s2[start:end] = row_s2

        cg = c.view(end - start, k // 16, 16)
        g_amax = cg.abs().amax(dim=2)
        g_scale_f32 = (g_amax / (6.0 * row_s2[:, None])).clamp(min=0.0, max=448.0)
        g_scale_fp8 = g_scale_f32.to(torch.float8_e4m3fn)
        s_e4m3[start:end] = g_scale_fp8.view(torch.uint8)

        eff_scale = (g_scale_fp8.float() * row_s2[:, None]).clamp(min=1e-12)
        scaled = cg / eff_scale[:, :, None]
        sign = (scaled < 0).to(torch.uint8) << 3
        mag = scaled.abs()
        code = torch.bucketize(mag, mids).to(torch.uint8)
        q = (sign | code).view(end - start, k // 2, 2)
        w_fp4[start:end] = q[:, :, 0] | (q[:, :, 1] << 4)

    return w_fp4, s_e4m3, s2


@cache_once
def _w4a16_module(n_warps: int, k_warps: int, m_tiles: int, split_k: int, l2_policy: int = 0):
    args = make_cpp_args(n_warps, k_warps, m_tiles, split_k, l2_policy)
    return load_jit(
        "sm120_w4a16_gemv",
        *args,
        cuda_files=["gemm/sm120_w4a16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::sm120_w4a16_gemv::Sm120W4A16Gemv<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def sm120_w4a16_gemv(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    s_e4m3: torch.Tensor,
    s2: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    n_warps: int | None = None,
    k_warps: int | None = None,
    split_k: int | None = None,
    l2_policy: int = 0,
) -> torch.Tensor:
    """SM120 PTX NVFP4 W4A16 GEMV for 1 <= M <= 16, K % 256 == 0, N % 16 == 0."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w_fp4.shape[0]
    m_tiles = 1 if m <= 8 else 2

    if n_warps is None or k_warps is None or split_k is None:
        if n >= 12288:
            # draft lm_head (248320, 188.9 us) & draft gate_up (12288, 10.46 us)
            n_warps, k_warps, split_k = 2, 1, 1
        elif m_tiles == 2:
            # Keep SMEM <= 26 KB for 9 <= M <= 16 (MTiles=2)
            n_warps, k_warps, split_k = 1, 2, 2
        elif n <= 3072 and k >= 6144:
            # draft down (2048x6144, 7.57 us) & draft fc (2048x10240, 11.01 us)
            n_warps, k_warps, split_k = 1, 4, 2
        else:
            # draft qkv/o (2560/2048 x 2048, 4.48 us)
            n_warps, k_warps, split_k = 1, 4, 1

    mod = _w4a16_module(n_warps, k_warps, m_tiles, split_k, l2_policy)
    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    else:
        out_2d = out.view(m, n)
    if split_k > 1:
        p = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    else:
        p = torch.empty((1,), dtype=torch.float32, device=x.device)
    mod.run(x2, w_fp4, s_e4m3, s2, out_2d, p)
    return out_2d.view(*lead, n) if out is None else out


class VegaNVFP4DraftLinear(torch.nn.Module):
    """Drop-in NVFP4 (M<=16) + FP8 (M>16) linear for DFlash2 draft layers."""

    def __init__(self, mod: torch.nn.Module, *, returns_tuple: bool = True):
        super().__init__()
        from sglang.srt.models._vega_fp8_gemv import quantize_fp8_per_channel

        w = mod.weight.data
        self.in_features = int(w.shape[1])
        self.out_features = int(w.shape[0])
        self.input_size = self.in_features
        self.output_size = self.out_features
        self.returns_tuple = returns_tuple
        self.quant_method = None
        bias = getattr(mod, "bias", None)
        self.register_buffer("bias", bias.data.clone() if bias is not None else None)
        w_fp4, s_e4m3, s2 = quantize_nvfp4_linear(w)
        self.register_buffer("weight_fp4", w_fp4)
        self.register_buffer("weight_s_e4m3", s_e4m3)
        self.register_buffer("weight_s2", s2)
        w_fp8, sc = quantize_fp8_per_channel(w)
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("weight_scale", sc)

    def forward(self, x: torch.Tensor):
        m = x.numel() // x.shape[-1]
        if 0 < m <= 16:
            out = sm120_w4a16_gemv(x, self.weight_fp4, self.weight_s_e4m3, self.weight_s2)
        else:
            from sglang.srt.models._vega_fp8_gemv import vega_w8a16_forward

            out = vega_w8a16_forward(x, self.weight_fp8, self.weight_scale)
        if self.bias is not None:
            out = out + self.bias
        if self.returns_tuple:
            return out, None
        return out
