# ruff: noqa
# type: ignore
"""FDAT-RD4 (FDATRD4): Fast high-capacity 2x SR architecture built for TensorRT 11.x BF16/FP16.

Architecture (v3 workhorse, ~4.3M params, ~45-50 FPS real-world via fdat-rd4-convert):
  1. Full-Res LR Edge Skip (stem_full) + Stems + Image-Space Residual Skip:
       * stem_full = Conv3x3(3->16) + SiLU at full LR resolution, packed into conv_first AND
         concatenated into the final 2x upsampler (eliminates PU2 1-px phase bias at ~0.3 ms cost).
       * stem="unshuffle" (default): LR -> [x, full] -> PixelUnshuffle(2) -> Conv3x3(76->128),
         plus bilinear 2x LR skip added to the upsampler output.
       * stem="resize": LR -> fixed zimg-exact 2x resize (mitchell/bicubic/spline36/lanczos)
         -> [PixelUnshuffle(4)(base_2x), PixelUnshuffle(2)(full)] -> Conv3x3(112->128), reusing
         the exact pre-resized 2x frame as the output residual skip (suppresses scrolling-text shimmer).
  2. 5 Residual Groups x 4 Blocks = 20 Blocks (15 Spatial + 5 Dictionary, C=128):
       * Spatial Window Attention with (10, 30) / (30, 10) windows, half-split 2D RoPE, and
         mask-free half-window pad-shifting ([H, V, H-shift, V-shift]).
       * pad = 60 in LR -> 0% padding waste on 360p, 480p, 540x720, 540x960, 1080x1920.
  3. High-Res Pooled-KV Token Dictionary Cross-Attention (5 blocks, 128 tokens, 3x3 pool):
       * Zero-transpose NHWC 3x3 block pooling on K/V (body H, W are multiples of 30 -> 3):
         2.8x finer global detail than 5x5 pooling while staying 100% FP16-safe at 1080p->4K.
  4. Flat Sequence-Resident Body + 2.0x GatedConvFFN (256 hidden = 4 x 64 planar tiles):
       * SwiGLU + 3x3 DWConv on value path across all 256 channels; single conv_after at body exit.
       * RMSNorm + export-folded LayerScale(0.1).
  5. Zero-Inference-Cost Training Conditioning (SlowGain x4 + Folded Per-Row Q/K WeightNorm):
       * Power-of-two SlowGain x4 on low-fan-in weights (RMSNorm, DWConv3x3, stem_full, Q/K norms)
         and per-row Q/K WeightNorm accelerate AdamW convergence and fold losslessly to 0.0 ms at
         inference / TensorRT export (call `prepare_for_export()`, or folded automatically on load).
  6. Progressive PixelShuffle x4 Tail (Conv3x3(128->64*4) -> PS2 -> SiLU -> cat(full) -> Conv3x3(80->12) -> PS2).

Backward-compatible with v2 FDAT-RD4 checkpoints (stem_full_dim=0, slow_gain=1.0, use_qk_wn=False).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import trunc_normal_
from torch.utils.checkpoint import checkpoint

from traiNNer.utils.registry import ARCH_REGISTRY

RD4_META_KEY = "MetaFDATRD4"
RD4_VERSION = 3
STEMS = ("resize", "unshuffle")
RESIZE_META_KEY = "pre.MetaResize"
DEFAULT_SLOW_GAIN = 4.0

# ONNX export form of attention scaling (training always uses SDPA):
ATTN_EXPORT_SCALE = "post"


# ============================================================================================
# Helpers
# ============================================================================================

def pixel_unshuffle(x: Tensor, r: int) -> Tensor:
    """== F.pixel_unshuffle, as explicit reshape/permute (clean ONNX/TensorRT)."""
    b, c, h, w = x.shape
    return x.reshape(b, c, h // r, r, w // r, r).permute(0, 1, 3, 5, 2, 4).reshape(b, c * r * r, h // r, w // r)


def pixel_shuffle(x: Tensor, r: int) -> Tensor:
    """== F.pixel_shuffle, as explicit reshape/permute (clean ONNX/TensorRT)."""
    b, c, h, w = x.shape
    oc = c // (r * r)
    return x.reshape(b, oc, r, r, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, oc, h * r, w * r)


def _dwconv3x3_nhwc(x_seq: Tensor, weight: Tensor, H: int, W: int) -> Tensor:
    """Exact 3x3 depthwise conv (padding=1, bias=None) on (B, H*W, C) without NCHW transpose."""
    B, L, C = x_seq.shape
    xp = F.pad(x_seq.reshape(B, H, W, C), (0, 0, 1, 1, 1, 1))
    w = weight.squeeze(1).to(x_seq.dtype)  # (C, 3, 3)
    acc = xp[:, :-2, :-2, :] * w[:, 0, 0]
    acc = acc + xp[:, :-2, 1:-1, :] * w[:, 0, 1]
    acc = acc + xp[:, :-2, 2:, :] * w[:, 0, 2]
    acc = acc + xp[:, 1:-1, :-2, :] * w[:, 1, 0]
    acc = acc + xp[:, 1:-1, 1:-1, :] * w[:, 1, 1]
    acc = acc + xp[:, 1:-1, 2:, :] * w[:, 1, 2]
    acc = acc + xp[:, 2:, :-2, :] * w[:, 2, 0]
    acc = acc + xp[:, 2:, 1:-1, :] * w[:, 2, 1]
    acc = acc + xp[:, 2:, 2:, :] * w[:, 2, 2]
    return acc.reshape(B, L, C)


def _apply_row_wn(w: Tensor, gain: Tensor | None, gain_scale: float, n_rows: int) -> Tensor:
    """Apply per-row WeightNorm to the first `n_rows` of `w` in FP32 (losslessly foldable at export)."""
    if gain is None:
        return w
    wf = w.float()
    g = gain.float() * gain_scale
    wn = wf[:n_rows] * (g / torch.linalg.vector_norm(wf[:n_rows], dim=1).clamp_min(1e-6)).unsqueeze(1)
    if n_rows < wf.shape[0]:
        return torch.cat((wn, wf[n_rows:]), dim=0).to(w.dtype)
    return wn.to(w.dtype)


class PixelUnshuffle(nn.Module):
    def __init__(self, r: int) -> None:
        super().__init__()
        self.r = r

    def forward(self, x: Tensor) -> Tensor:
        return pixel_unshuffle(x, self.r)


class RMSNorm(nn.Module):
    """Single-pass Root Mean Square LayerNorm with optional export-folded SlowGain."""

    def __init__(self, dim: int, eps: float = 1e-5, weight_gain: float = 1.0) -> None:
        super().__init__()
        self.eps = eps
        self.weight_gain = float(weight_gain)
        self.weight = nn.Parameter(torch.full((dim,), 1.0 / self.weight_gain))

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight if self.weight_gain == 1.0 else (self.weight * self.weight_gain)
        if torch.onnx.is_in_onnx_export():
            rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * w.to(x.dtype)
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * w.to(x.dtype)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x.div(keep) * (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor_()


def _attention(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    if torch.onnx.is_in_onnx_export():
        if ATTN_EXPORT_SCALE == "pre":
            a = (q * scale) @ k.transpose(-2, -1)
        else:
            a = (q @ k.transpose(-2, -1)) * scale
        return F.softmax(a, dim=-1) @ v
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


# ============================================================================================
# Fixed 2x pre-resize (zimg / VapourSynth exact, optional stem="resize")
# ============================================================================================

RESIZE_KERNELS = ("bicubic", "spline16", "spline36", "spline64", "lanczos")
RESIZE_ALIASES = {"mitchell": ("bicubic", 1 / 3, 1 / 3), "catmull_rom": ("bicubic", 0.0, 0.5)}


def resolve_resize(kernel="bicubic", b=0.0, c=0.5, taps=3):
    if kernel in RESIZE_ALIASES:
        kernel, b, c = RESIZE_ALIASES[kernel]
    if kernel not in RESIZE_KERNELS:
        raise ValueError(f"resize kernel must be one of {RESIZE_KERNELS + tuple(RESIZE_ALIASES)}, got {kernel!r}")
    if kernel == "lanczos":
        if int(taps) != taps or not 1 <= taps <= 8:
            raise ValueError(f"lanczos taps must be an integer in 1..8, got {taps}")
        return kernel, 0.0, 0.0, int(taps)
    if kernel != "bicubic":
        b, c = 0.0, 0.0
    return kernel, float(b), float(c), 0


def _resize_kernel(kernel, b=0.0, c=0.5, taps=3):
    if kernel == "bicubic":
        def k(x):
            x = abs(x)
            if x < 1:
                return ((12 - 9 * b - 6 * c) * x**3 + (-18 + 12 * b + 6 * c) * x**2 + (6 - 2 * b)) / 6
            if x < 2:
                return ((-b - 6 * c) * x**3 + (6 * b + 30 * c) * x**2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6
            return 0.0
        return 2, k
    if kernel == "spline16":
        def k(x):
            x = abs(x)
            if x < 1:
                return ((x - 9 / 5) * x - 1 / 5) * x + 1
            if x < 2:
                x -= 1
                return ((-1 / 3 * x + 4 / 5) * x - 7 / 15) * x
            return 0.0
        return 2, k
    if kernel == "spline36":
        def k(x):
            x = abs(x)
            if x < 1:
                return ((13 / 11 * x - 453 / 209) * x - 3 / 209) * x + 1
            if x < 2:
                x -= 1
                return ((-6 / 11 * x + 270 / 209) * x - 156 / 209) * x
            if x < 3:
                x -= 2
                return ((1 / 11 * x - 45 / 209) * x + 26 / 209) * x
            return 0.0
        return 3, k
    if kernel == "spline64":
        def k(x):
            x = abs(x)
            if x < 1:
                return ((49 / 41 * x - 6387 / 2911) * x - 3 / 2911) * x + 1
            if x < 2:
                x -= 1
                return ((-24 / 41 * x + 4032 / 2911) * x - 2328 / 2911) * x
            if x < 3:
                x -= 2
                return ((6 / 41 * x - 1008 / 2911) * x + 582 / 2911) * x
            if x < 4:
                x -= 3
                return ((-1 / 41 * x + 168 / 2911) * x - 97 / 2911) * x
            return 0.0
        return 4, k
    if kernel == "lanczos":
        def sinc(x):
            return 1.0 if x == 0 else math.sin(math.pi * x) / (math.pi * x)

        def k(x):
            x = abs(x)
            return sinc(x) * sinc(x / taps) if x < taps else 0.0
        return int(taps), k
    raise ValueError(f"unknown resize kernel {kernel!r}")


def resize2x_weight(ch=3, kernel="bicubic", b=0.0, c=0.5, taps=3, dtype=torch.float32):
    kernel, b, c, taps = resolve_resize(kernel, b, c, taps)
    r, k = _resize_kernel(kernel, b, c, taps)
    ph = torch.tensor([[k(o - p) for o in range(-r, r + 1)] for p in (-0.25, 0.25)], dtype=torch.float64)
    ph = ph / ph.sum(1, keepdim=True)
    w = torch.einsum("ai,bj->abij", ph, ph).reshape(4, 1, 2 * r + 1, 2 * r + 1)
    return w.repeat(ch, 1, 1, 1).to(dtype)


def _sym_pad(x: Tensor, r: int) -> Tensor:
    dev = None if torch.onnx.is_in_onnx_export() else x.device
    for dim in (-2, -1):
        n = x.shape[dim]
        idx = torch.cat([
            torch.arange(r - 1, -1, -1, device=dev),
            torch.arange(n, device=dev),
            torch.arange(n - 1, n - 1 - r, -1, device=dev),
        ]).clamp(0, n - 1)
        if dev is None:
            idx = idx.to(x.device)
        x = x.index_select(dim, idx)
    return x


def resize_meta(kernel="bicubic", b=0.0, c=0.5, taps=3):
    kernel, b, c, taps = resolve_resize(kernel, b, c, taps)
    p1, p2 = (float(taps), 0.0) if kernel == "lanczos" else (b, c)
    return torch.tensor([2.0, float(RESIZE_KERNELS.index(kernel)), p1, p2], dtype=torch.float32)


def normalize_resize_meta(t):
    t = t.detach().float().flatten().cpu()
    if t.numel() == 3:
        return torch.tensor([float(t[0]), 0.0, float(t[1]), float(t[2])], dtype=torch.float32)
    if t.numel() != 4:
        raise ValueError(f"bad {RESIZE_META_KEY} marker of length {t.numel()}")
    return t


def resize_kwargs_from_meta(t):
    t = normalize_resize_meta(t)
    kernel = RESIZE_KERNELS[int(round(float(t[1])))]
    if kernel == "lanczos":
        return dict(resize_kernel=kernel, bicubic_b=0.0, bicubic_c=0.0, lanczos_taps=int(round(float(t[2]))))
    b, c = float(t[2]), float(t[3])
    for _, ab, ac in RESIZE_ALIASES.values():
        if abs(b - ab) < 1e-6 and abs(c - ac) < 1e-6:
            b, c = ab, ac
    return dict(resize_kernel=kernel, bicubic_b=b, bicubic_c=c, lanczos_taps=3)


def describe_resize(t):
    kw = resize_kwargs_from_meta(t)
    kern = kw["resize_kernel"]
    if kern == "lanczos":
        return f"lanczos{kw['lanczos_taps']}"
    if kern == "bicubic":
        for name, (_, b, c) in RESIZE_ALIASES.items():
            if abs(kw["bicubic_b"] - b) < 1e-6 and abs(kw["bicubic_c"] - c) < 1e-6:
                return name
        return f"bicubic(b={kw['bicubic_b']:g},c={kw['bicubic_c']:g})"
    return kern


class FixedResize2x(nn.Module):
    """Fixed, deterministic, center-aligned 2x resize; bit-matches zimg / VapourSynth resize.*."""

    def __init__(self, ch=3, kernel="bicubic", b=0.0, c=0.5, taps=3):
        super().__init__()
        kernel, b, c, taps = resolve_resize(kernel, b, c, taps)
        self.register_buffer("w", resize2x_weight(ch, kernel, b, c, taps), persistent=False)
        self.register_buffer("MetaResize", resize_meta(kernel, b, c, taps))

    def forward(self, x: Tensor) -> Tensor:
        r = (self.w.shape[-1] - 1) // 2
        y = F.conv2d(_sym_pad(x, r), self.w.to(x.dtype), groups=x.shape[1])
        return pixel_shuffle(y, 2)


# ============================================================================================
# 2D RoPE (half-split layout: [y_re, x_re, y_im, x_im] -> single chunk(2) + cat)
# ============================================================================================

def _build_rope_2d(wh: int, ww: int, head_dim: int, theta: float = 100.0) -> tuple[Tensor, Tensor]:
    """Precompute 2D rotary cos/sin tables of shape (1, 1, wh*ww, head_dim)."""
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    qdim = head_dim // 4
    inv_freq = 1.0 / (theta ** (torch.arange(0, qdim, dtype=torch.float32) / qdim))
    ys = torch.arange(wh, dtype=torch.float32)
    xs = torch.arange(ww, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ay = gy.reshape(-1, 1) * inv_freq[None, :]
    ax = gx.reshape(-1, 1) * inv_freq[None, :]
    angles = torch.cat([ay, ax], dim=-1)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).reshape(1, 1, wh * ww, head_dim)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).reshape(1, 1, wh * ww, head_dim)
    return cos, sin


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)


# ============================================================================================
# Attention & FFN Blocks
# ============================================================================================

class SpatialWindowRoPEAttention(nn.Module):
    """Bias-free spatial window attention with 2D RoPE, pad-shift, and foldable Q/K WeightNorm."""

    def __init__(self, dim: int, window_size: tuple[int, int] = (10, 30), num_heads: int = 4,
                 shift: bool = False, qkv_bias: bool = False, rope_theta: float = 100.0,
                 use_qk_wn: bool = True, wn_gain_scale: float = DEFAULT_SLOW_GAIN) -> None:
        super().__init__()
        self.dim = dim
        self.wh, self.ww = window_size
        self.sh = self.wh // 2 if shift else 0
        self.sw = self.ww // 2 if shift else 0
        self.nh = num_heads
        self.hd = dim // num_heads
        self.scale = self.hd ** -0.5
        self.wn_gain_scale = float(wn_gain_scale)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_wn_gain: nn.Parameter | None = (
            nn.Parameter(torch.ones(dim * 2)) if use_qk_wn else None
        )
        self.proj = nn.Linear(dim, dim)
        cos, sin = _build_rope_2d(self.wh, self.ww, self.hd, theta=rope_theta)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def _project_qkv(self, xw: Tensor) -> Tensor:
        w = _apply_row_wn(self.qkv.weight, self.qkv_wn_gain, self.wn_gain_scale, self.dim * 2)
        return F.linear(xw, w.to(xw.dtype), self.qkv.bias)

    def forward(self, x: Tensor, H: int, W: int, out_scale: Tensor | None = None) -> Tensor:
        B, L, C = x.shape
        wh, ww = self.wh, self.ww
        sh, sw = self.sh, self.sw

        if sh > 0 or sw > 0:
            pb = wh - sh if sh > 0 else 0
            pr = ww - sw if sw > 0 else 0
            x_hw = F.pad(x.reshape(B, H, W, C), (0, 0, sw, pr, sh, pb))
            Hp, Wp = H + sh + pb, W + sw + pr
        else:
            pad_b = (wh - H % wh) % wh
            pad_r = (ww - W % ww) % ww
            if pad_r > 0 or pad_b > 0:
                x_hw = F.pad(x.reshape(B, H, W, C), (0, 0, 0, pad_r, 0, pad_b))
            else:
                x_hw = x.reshape(B, H, W, C)
            Hp, Wp = H + pad_b, W + pad_r

        N = wh * ww
        xw = (x_hw.reshape(B, Hp // wh, wh, Wp // ww, ww, C)
              .permute(0, 1, 3, 2, 4, 5).contiguous().reshape(-1, N, C))
        q, k, v = self._project_qkv(xw).reshape(-1, N, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = self._rope_cos.to(q.dtype), self._rope_sin.to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        xw = _attention(q, k, v, self.scale).transpose(1, 2).reshape(-1, N, C)

        if out_scale is not None and torch.onnx.is_in_onnx_export():
            w = self.proj.weight * out_scale[:, None]
            b = None if self.proj.bias is None else self.proj.bias * out_scale
            xw = F.linear(xw, w.to(xw.dtype), None if b is None else b.to(xw.dtype))
        else:
            xw = self.proj(xw)

        x_out = (xw.reshape(B, Hp // wh, Wp // ww, wh, ww, C)
                 .permute(0, 1, 3, 2, 4, 5).contiguous().reshape(B, Hp, Wp, C))
        if sh > 0 or sw > 0:
            end_h = -(wh - sh) if sh > 0 else None
            end_w = -(ww - sw) if sw > 0 else None
            x_out = x_out[:, sh:end_h, sw:end_w, :].contiguous()
        elif Hp != H or Wp != W:
            x_out = x_out[:, :H, :W, :].contiguous()
        x_out = x_out.reshape(B, L, C)
        if out_scale is not None and not torch.onnx.is_in_onnx_export():
            x_out = x_out * out_scale.to(x_out.dtype)
        return x_out


class PooledDictionaryCrossAttention(nn.Module):
    """Global token-dictionary cross-attention with zero-transpose NHWC spatial pooling on K/V."""

    def __init__(self, dim: int, num_tokens: int = 128, num_heads: int = 4,
                 pool: int = 3, qkv_bias: bool = False,
                 use_qk_wn: bool = True, wn_gain_scale: float = DEFAULT_SLOW_GAIN) -> None:
        super().__init__()
        self.dim = dim
        self.nh = num_heads
        self.hd = dim // num_heads
        self.pool = pool
        self.scale = self.hd ** -0.5
        self.wn_gain_scale = float(wn_gain_scale)
        self.dictionary = nn.Parameter(torch.zeros(num_tokens, dim))
        trunc_normal_(self.dictionary, std=0.02)
        self.r_kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.d_norm = RMSNorm(dim, weight_gain=wn_gain_scale)
        self.e_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.e_kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.rk_wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(dim)) if use_qk_wn else None
        self.eq_wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(dim)) if use_qk_wn else None
        self.ek_wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(dim)) if use_qk_wn else None
        self.proj = nn.Linear(dim, dim)

    def _mha(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        B, Lq, C = q.shape
        Lk = k.shape[1]
        q = q.reshape(B, Lq, self.nh, self.hd).permute(0, 2, 1, 3)
        k = k.reshape(B, Lk, self.nh, self.hd).permute(0, 2, 1, 3)
        v = v.reshape(B, Lk, self.nh, self.hd).permute(0, 2, 1, 3)
        return _attention(q, k, v, self.scale).permute(0, 2, 1, 3).reshape(B, Lq, C)

    def forward(self, x: Tensor, H: int, W: int, out_scale: Tensor | None = None) -> Tensor:
        B, _, C = x.shape
        p = self.pool
        if p > 1:
            xp = x.reshape(B, H // p, p, W // p, p, C).mean(dim=(2, 4)).reshape(B, -1, C)
        else:
            xp = x
        d = self.dictionary.unsqueeze(0).expand(B, -1, -1)
        w_rkv = _apply_row_wn(self.r_kv.weight, self.rk_wn_gain, self.wn_gain_scale, self.dim)
        rk, rv = F.linear(xp, w_rkv.to(xp.dtype), self.r_kv.bias).chunk(2, dim=-1)
        d = d + self._mha(d, rk, rv)

        dn = self.d_norm(d)
        w_ekv = _apply_row_wn(self.e_kv.weight, self.ek_wn_gain, self.wn_gain_scale, self.dim)
        ek, ev = F.linear(dn, w_ekv.to(dn.dtype), self.e_kv.bias).chunk(2, dim=-1)
        w_eq = _apply_row_wn(self.e_q.weight, self.eq_wn_gain, self.wn_gain_scale, self.dim)
        eq = F.linear(x, w_eq.to(x.dtype), self.e_q.bias)
        out = self._mha(eq, ek, ev)
        if out_scale is not None and torch.onnx.is_in_onnx_export():
            w = self.proj.weight * out_scale[:, None]
            b = None if self.proj.bias is None else self.proj.bias * out_scale
            return F.linear(out, w.to(out.dtype), None if b is None else b.to(out.dtype))
        out = self.proj(out)
        if out_scale is not None:
            out = out * out_scale.to(out.dtype)
        return out


class GatedConvFFN(nn.Module):
    """SwiGLU-style Gated Conv-FFN: Linear(C->2H) -> split(u, v) -> DWConv3x3(u) * SiLU(v) -> Linear(H->C)."""

    def __init__(self, dim: int, expansion_ratio: float = 2.0, drop: float = 0.0,
                 dw_gain: float = DEFAULT_SLOW_GAIN) -> None:
        super().__init__()
        hd = int(round(dim * expansion_ratio))
        self.dw_gain = float(dw_gain)
        self.fc1 = nn.Linear(dim, hd * 2, bias=False)
        self.dwconv = nn.Conv2d(hd, hd, 3, 1, 1, groups=hd, bias=False)
        self.fc2 = nn.Linear(hd, dim, bias=False)
        self.drop = nn.Dropout(drop)
        self._nhwc_dw = False

    def forward(self, x: Tensor, H: int, W: int, out_scale: Tensor | None = None) -> Tensor:
        B, L, _ = x.shape
        u, v = self.fc1(x).chunk(2, dim=-1)
        dw_w = self.dwconv.weight if self.dw_gain == 1.0 else (self.dwconv.weight * self.dw_gain)
        if self._nhwc_dw or torch.onnx.is_in_onnx_export():
            u = _dwconv3x3_nhwc(u, dw_w, H, W)
        else:
            hd = u.shape[-1]
            u = F.conv2d(u.transpose(1, 2).reshape(B, hd, H, W), dw_w.to(u.dtype), None, 1, 1, 1, hd)
            u = u.reshape(B, hd, L).transpose(1, 2)
        h = self.drop(u * F.silu(v))
        if out_scale is not None and torch.onnx.is_in_onnx_export():
            w = self.fc2.weight * out_scale[:, None]
            return F.linear(h, w.to(h.dtype))
        out = self.drop(self.fc2(h))
        if out_scale is not None:
            out = out * out_scale.to(out.dtype)
        return out


class RD4Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: tuple[int, int], ffn_exp: float,
                 btype: str, dp: float, shift: bool = False, num_dict_tokens: int = 128,
                 dict_pool: int = 3, layer_scale_init: float = 0.1, qkv_bias: bool = False,
                 slow_gain: float = DEFAULT_SLOW_GAIN, use_qk_wn: bool = True) -> None:
        super().__init__()
        self.btype = btype
        self.n1 = RMSNorm(dim, weight_gain=slow_gain)
        self.n2 = RMSNorm(dim, weight_gain=slow_gain)
        if btype == "spatial":
            self.attn = SpatialWindowRoPEAttention(
                dim, window_size, num_heads, shift=shift, qkv_bias=qkv_bias,
                use_qk_wn=use_qk_wn, wn_gain_scale=slow_gain,
            )
        elif btype == "dictionary":
            self.attn = PooledDictionaryCrossAttention(
                dim, num_dict_tokens, num_heads, pool=dict_pool, qkv_bias=qkv_bias,
                use_qk_wn=use_qk_wn, wn_gain_scale=slow_gain,
            )
        else:
            raise ValueError(f"Unknown RD4 block type {btype!r}; expected 'spatial' or 'dictionary'")
        self.ls1 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.ls2 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.dp = DropPath(dp) if dp > 0.0 else nn.Identity()
        self.ffn = GatedConvFFN(dim, ffn_exp, dw_gain=slow_gain)

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:
        x = x + self.dp(self.attn(self.n1(x), H, W, out_scale=self.ls1))
        return x + self.dp(self.ffn(self.n2(x), H, W, out_scale=self.ls2))


class RD4ResidualGroup(nn.Module):
    """Pure sequence-layout residual group (blocks already form a Pre-RMSNorm residual highway)."""

    def __init__(self, dim: int, depth: int, num_heads: int, split_size: tuple[int, int],
                 ffn_exp: float, pattern: list[str], dp_rates: list[float],
                 num_dict_tokens: int = 128, dict_pool: int = 3, start_sp: int = 0,
                 layer_scale_init: float = 0.1, slow_gain: float = DEFAULT_SLOW_GAIN,
                 use_qk_wn: bool = True, add_group_residual: bool = False,
                 use_checkpoint: bool = False) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.add_group_residual = add_group_residual
        s0, s1 = split_size
        blocks, sp = [], start_sp
        for i in range(depth):
            btype = pattern[i % len(pattern)]
            if btype == "spatial":
                phase = sp % 4
                ws = (s0, s1) if (phase % 2 == 0) else (s1, s0)
                shift = phase >= 2
                sp += 1
            else:
                ws, shift = (s0, s1), False
            blocks.append(RD4Block(
                dim, num_heads, ws, ffn_exp, btype, dp_rates[i],
                shift=shift, num_dict_tokens=num_dict_tokens,
                dict_pool=dict_pool, layer_scale_init=layer_scale_init,
                slow_gain=slow_gain, use_qk_wn=use_qk_wn,
            ))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x_seq: Tensor, H: int, W: int) -> Tensor:
        residual = x_seq
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x_seq = checkpoint(block, x_seq, H, W, use_reentrant=False)
            else:
                x_seq = block(x_seq, H, W)
        return (x_seq + residual) if self.add_group_residual else x_seq


# ============================================================================================
# Native PixelShuffle x4 Upsampler (with optional full-res LR edge skip concatenation)
# ============================================================================================

class PixelShuffle4x(nn.Module):
    """Progressive 2x + 2x PixelShuffle tail with optional LR-resolution skip feature fusion."""

    def __init__(self, embed_dim: int, num_out_ch: int, mid_dim: int = 64, skip_dim: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(embed_dim, mid_dim * 4, 3, 1, 1)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(mid_dim + skip_dim, num_out_ch * 4, 3, 1, 1)

    def forward(self, x: Tensor, skip: Tensor | None = None) -> Tensor:
        x = self.act(pixel_shuffle(self.conv1(x), 2))
        if skip is not None:
            x = torch.cat((x, skip.to(x.dtype)), dim=1)
        return pixel_shuffle(self.conv2(x), 2)


# ============================================================================================
# FDATRD4
# ============================================================================================

class FDATRD4(nn.Module):
    """2x SR. LR in, 2x out. stem='unshuffle' (default) or stem='resize' (zimg-exact 2x pre-resize)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 2,
        embed_dim: int = 128,
        num_groups: int = 5,
        depth_per_group: int = 1,
        num_heads: int = 4,
        split_size: tuple[int, int] = (10, 30),
        num_dict_tokens: int = 128,
        dict_pool: int = 3,
        ffn_expansion_ratio: float = 2.0,
        upsampler_mid_dim: int = 64,
        stem_full_dim: int = 16,
        group_block_pattern: list[str] | None = None,
        drop_path_rate: float = 0.1,
        layer_scale_init: float = 0.1,
        slow_gain: float = DEFAULT_SLOW_GAIN,
        use_qk_wn: bool = True,
        add_group_residual: bool = False,
        stem: str = "unshuffle",
        resize_kernel: str = "bicubic",
        bicubic_b: float = 0.0,
        bicubic_c: float = 0.5,
        lanczos_taps: int = 3,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError("FDATRD4 is a 2x model; use scale=2")
        if stem not in STEMS:
            raise ValueError(f"stem must be one of {STEMS}, got {stem!r}")
        if embed_dim % num_heads != 0 or (embed_dim // num_heads) % 4 != 0:
            raise ValueError("embed_dim must be divisible by num_heads and head_dim by 4 (for 2D RoPE)")
        split_size = tuple(split_size)
        if group_block_pattern is None:
            group_block_pattern = ["spatial", "spatial", "spatial", "dictionary"]
        self.stem = stem
        self.upscale = 2
        self.split_size = split_size
        self.dict_pool = dict_pool
        self.stem_full_dim = int(stem_full_dim)
        self.slow_gain = float(slow_gain)
        align = math.lcm(*split_size, dict_pool)
        if stem == "resize":
            self.pre = FixedResize2x(num_in_ch, resize_kernel, bicubic_b, bicubic_c, lanczos_taps)
            r = 4
            stem_in_ch = num_in_ch * 16 + self.stem_full_dim * 4
        else:
            r = 2
            stem_in_ch = (num_in_ch + self.stem_full_dim) * 4
        self.pad = r * align
        self.pad_lr = 2 * align

        self.stem_full: nn.Conv2d | None = (
            nn.Conv2d(num_in_ch, self.stem_full_dim, 3, 1, 1, bias=True)
            if self.stem_full_dim > 0 else None
        )
        self.conv_first = nn.Sequential(
            PixelUnshuffle(r),
            nn.Conv2d(stem_in_ch, embed_dim, 3, 1, 1, bias=True),
        )

        ad = depth_per_group * len(group_block_pattern)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_groups * ad)]
        spg = sum(1 for j in range(ad) if group_block_pattern[j % len(group_block_pattern)] == "spatial")
        self.groups = nn.ModuleList([
            RD4ResidualGroup(
                embed_dim, ad, num_heads, split_size, ffn_expansion_ratio,
                group_block_pattern, dpr[i * ad:(i + 1) * ad], num_dict_tokens,
                dict_pool=dict_pool, start_sp=i * spg,
                layer_scale_init=layer_scale_init, slow_gain=self.slow_gain,
                use_qk_wn=use_qk_wn, add_group_residual=add_group_residual,
                use_checkpoint=use_checkpoint,
            )
            for i in range(num_groups)
        ])
        self.conv_after = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False)
        self.upsampler = PixelShuffle4x(embed_dim, num_out_ch, mid_dim=upsampler_mid_dim, skip_dim=self.stem_full_dim)
        self.register_buffer(
            RD4_META_KEY,
            torch.tensor([
                4.0, float(STEMS.index(stem)), float(RD4_VERSION),
                float(split_size[0]), float(split_size[1]), float(num_heads),
                float(dict_pool), float(self.slow_gain),
            ], dtype=torch.float32),
        )
        self.apply(self._init_weights)
        self._init_slow_gain_and_wn()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, RMSNorm):
            nn.init.constant_(m.weight, 1.0 / m.weight_gain)

    @torch.no_grad()
    def _init_slow_gain_and_wn(self) -> None:
        """Make SlowGain x4 and per-row Q/K WeightNorm an exact mathematical identity at step 0."""
        if self.stem_full is not None and self.slow_gain != 1.0:
            self.stem_full.weight.data.div_(self.slow_gain)
        # Small residual head init so step-0 starts cleanly near base_2x with healthy step-1 gradients
        trunc_normal_(self.upsampler.conv2.weight, std=0.002)
        for m in self.modules():
            if isinstance(m, GatedConvFFN) and m.dw_gain != 1.0:
                m.dwconv.weight.data.div_(m.dw_gain)
            elif isinstance(m, SpatialWindowRoPEAttention) and m.qkv_wn_gain is not None:
                norms = torch.linalg.vector_norm(m.qkv.weight.float()[: m.dim * 2], dim=1)
                m.qkv_wn_gain.data.copy_(norms / m.wn_gain_scale)
            elif isinstance(m, PooledDictionaryCrossAttention):
                if m.rk_wn_gain is not None:
                    norms = torch.linalg.vector_norm(m.r_kv.weight.float()[: m.dim], dim=1)
                    m.rk_wn_gain.data.copy_(norms / m.wn_gain_scale)
                if m.eq_wn_gain is not None:
                    norms = torch.linalg.vector_norm(m.e_q.weight.float(), dim=1)
                    m.eq_wn_gain.data.copy_(norms / m.wn_gain_scale)
                if m.ek_wn_gain is not None:
                    norms = torch.linalg.vector_norm(m.e_kv.weight.float()[: m.dim], dim=1)
                    m.ek_wn_gain.data.copy_(norms / m.wn_gain_scale)

    @torch.no_grad()
    def prepare_for_export(self) -> "FDATRD4":
        """Losslessly fold SlowGain x4 and Q/K WeightNorm into plain tensors (0.0 ms inference overhead)."""
        if self.stem_full is not None and self.slow_gain != 1.0:
            self.stem_full.weight.data.mul_(self.slow_gain)
        self.slow_gain = 1.0
        for m in self.modules():
            if isinstance(m, RMSNorm) and m.weight_gain != 1.0:
                m.weight.data.mul_(m.weight_gain)
                m.weight_gain = 1.0
            elif isinstance(m, GatedConvFFN) and m.dw_gain != 1.0:
                m.dwconv.weight.data.mul_(m.dw_gain)
                m.dw_gain = 1.0
            elif isinstance(m, SpatialWindowRoPEAttention):
                if m.qkv_wn_gain is not None:
                    w = _apply_row_wn(m.qkv.weight, m.qkv_wn_gain, m.wn_gain_scale, m.dim * 2)
                    m.qkv.weight.data.copy_(w)
                    m.qkv_wn_gain = None
                m.wn_gain_scale = 1.0
            elif isinstance(m, PooledDictionaryCrossAttention):
                if m.rk_wn_gain is not None:
                    m.r_kv.weight.data.copy_(_apply_row_wn(m.r_kv.weight, m.rk_wn_gain, m.wn_gain_scale, m.dim))
                    m.rk_wn_gain = None
                if m.eq_wn_gain is not None:
                    m.e_q.weight.data.copy_(_apply_row_wn(m.e_q.weight, m.eq_wn_gain, m.wn_gain_scale, m.dim))
                    m.eq_wn_gain = None
                if m.ek_wn_gain is not None:
                    m.e_kv.weight.data.copy_(_apply_row_wn(m.e_kv.weight, m.ek_wn_gain, m.wn_gain_scale, m.dim))
                    m.ek_wn_gain = None
                m.wn_gain_scale = 1.0
        meta = getattr(self, RD4_META_KEY)
        if meta.numel() >= 8:
            meta[7] = 1.0
        return self

    def load_state_dict(self, state_dict, *args, **kwargs):
        sd = dict(state_dict)
        if RD4_META_KEY in sd:
            meta = sd[RD4_META_KEY].flatten()
            stem_ckpt = STEMS[int(round(float(meta[1])))]
            if stem_ckpt != self.stem:
                raise ValueError(f"checkpoint stem '{stem_ckpt}' != model stem '{self.stem}'")
            if meta.numel() >= 3 and int(round(float(meta[2]))) > RD4_VERSION:
                raise ValueError(f"checkpoint RD4 version {int(round(float(meta[2])))} > supported {RD4_VERSION}")
        sd[RD4_META_KEY] = getattr(self, RD4_META_KEY).clone()
        if self.stem == "resize":
            mine = self.pre.MetaResize
            if RESIZE_META_KEY in sd:
                theirs = normalize_resize_meta(sd[RESIZE_META_KEY])
                if not torch.allclose(theirs, mine.float().cpu(), atol=1e-6):
                    raise ValueError(f"checkpoint resize {describe_resize(theirs)} != model's {describe_resize(mine)}")
                sd[RESIZE_META_KEY] = theirs.to(mine.device)
            else:
                sd[RESIZE_META_KEY] = mine.clone()
        elif RESIZE_META_KEY in sd:
            raise ValueError("checkpoint has a pre-resize; use stem='resize'")
        return super().load_state_dict(sd, *args, **kwargs)

    @staticmethod
    def _pad_to(x: Tensor, mult: int) -> Tensor:
        h, w = x.shape[-2], x.shape[-1]
        mph = (mult - h % mult) % mult
        mpw = (mult - w % mult) % mult
        if mph == 0 and mpw == 0:
            return x
        mode = "replicate" if (mph >= h or mpw >= w) else "reflect"
        return F.pad(x, (0, mpw, 0, mph), mode)

    def check_img_size(self, x: Tensor, h: int, w: int) -> Tensor:
        return self._pad_to(x, self.pad)

    def _run_stem_full(self, x_lr_pad: Tensor) -> Tensor:
        assert self.stem_full is not None
        w = self.stem_full.weight if self.slow_gain == 1.0 else (self.stem_full.weight * self.slow_gain)
        return F.silu(F.conv2d(x_lr_pad, w.to(x_lr_pad.dtype), self.stem_full.bias, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape
        if self.stem == "resize":
            base_2x = self.pre(x)
            oh, ow = base_2x.shape[-2:]
            base_pad = self._pad_to(base_2x, self.pad)
            if self.stem_full is not None:
                x_lr_pad = self._pad_to(x, self.pad_lr)
                full = self._run_stem_full(x_lr_pad)
                x_cat = torch.cat((self.conv_first[0](base_pad), pixel_unshuffle(full, 2)), dim=1)
                x_shallow = self.conv_first[1](x_cat)
            else:
                full = None
                x_shallow = self.conv_first(base_pad)
        else:
            oh, ow = 2 * h, 2 * w
            base_2x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x_lr_pad = self._pad_to(x, self.pad_lr)
            if self.stem_full is not None:
                full = self._run_stem_full(x_lr_pad)
                x_shallow = self.conv_first(torch.cat((x_lr_pad, full), dim=1))
            else:
                full = None
                x_shallow = self.conv_first(x_lr_pad)

        B, C, H, W = x_shallow.shape
        x_seq = x_shallow.reshape(B, C, H * W).transpose(1, 2).contiguous()
        for group in self.groups:
            x_seq = group(x_seq, H, W)
        x_deep = self.conv_after(x_seq.transpose(1, 2).reshape(B, C, H, W))
        res_2x = self.upsampler(x_deep + x_shallow, skip=full)[:, :, :oh, :ow]
        return base_2x + res_2x


# ============================================================================================
# Config detection (converter / spandrel, supports both v2 and v3 checkpoints)
# ============================================================================================

def fdat_rd4_config_from_state_dict(sd) -> dict:
    if RD4_META_KEY not in sd:
        raise ValueError(f"not an FDATRD4 checkpoint (missing {RD4_META_KEY})")
    meta = sd[RD4_META_KEY].detach().float().flatten().cpu()
    if meta.numel() < 7:
        raise ValueError(f"malformed {RD4_META_KEY} marker of length {meta.numel()}")
    stem = STEMS[int(round(float(meta[1])))]
    version = int(round(float(meta[2])))
    if version > RD4_VERSION:
        raise ValueError(f"checkpoint RD4 version {version} > supported {RD4_VERSION}")
    split_size = (int(round(float(meta[3]))), int(round(float(meta[4]))))
    num_heads = int(round(float(meta[5])))
    dict_pool = int(round(float(meta[6])))
    slow_gain = float(meta[7]) if meta.numel() >= 8 else 1.0

    r = 4 if stem == "resize" else 2
    w_first = sd["conv_first.1.weight"]
    embed_dim, stem_in = w_first.shape[0], w_first.shape[1]
    if "stem_full.weight" in sd:
        stem_full_dim = sd["stem_full.weight"].shape[0]
        num_in_ch = sd["stem_full.weight"].shape[1]
    else:
        stem_full_dim = 0
        if stem_in % (r * r) != 0:
            raise ValueError(f"stem input channels {stem_in} do not match stem '{stem}'")
        num_in_ch = stem_in // (r * r)
    upsampler_mid_dim = sd["upsampler.conv1.weight"].shape[0] // 4
    num_out_ch = sd["upsampler.conv2.weight"].shape[0] // 4

    def count(prefix: str) -> int:
        n = 0
        while any(k.startswith(f"{prefix}.{n}.") for k in sd):
            n += 1
        return n

    num_groups = count("groups")
    num_blocks = count("groups.0.blocks")
    types = [
        "dictionary" if f"groups.0.blocks.{i}.attn.dictionary" in sd else "spatial"
        for i in range(num_blocks)
    ]
    period = next(
        p for p in range(1, num_blocks + 1)
        if num_blocks % p == 0 and all(types[i] == types[i % p] for i in range(num_blocks))
    )
    num_dict_tokens = (
        sd[f"groups.0.blocks.{types.index('dictionary')}.attn.dictionary"].shape[0]
        if "dictionary" in types else 64
    )
    ffn_hd = sd["groups.0.blocks.0.ffn.fc2.weight"].shape[1]
    use_qk_wn = any(k.endswith(".qkv_wn_gain") for k in sd)
    cfg = dict(
        num_in_ch=num_in_ch,
        num_out_ch=num_out_ch,
        scale=2,
        embed_dim=embed_dim,
        num_groups=num_groups,
        depth_per_group=num_blocks // period,
        num_heads=num_heads,
        split_size=split_size,
        num_dict_tokens=num_dict_tokens,
        dict_pool=dict_pool,
        ffn_expansion_ratio=float(ffn_hd) / embed_dim,
        upsampler_mid_dim=upsampler_mid_dim,
        stem_full_dim=stem_full_dim,
        slow_gain=slow_gain,
        use_qk_wn=use_qk_wn,
        add_group_residual=(version <= 2),
        group_block_pattern=types[:period],
        stem=stem,
    )
    if stem == "resize":
        rmeta = sd.get(RESIZE_META_KEY)
        cfg.update(resize_kwargs_from_meta(rmeta) if rmeta is not None else {})
    return cfg


def fdat_rd4_from_state_dict(sd, **override) -> FDATRD4:
    cfg = fdat_rd4_config_from_state_dict(sd)
    cfg.update(override)
    model = FDATRD4(**cfg)
    model.load_state_dict(sd, strict=True)
    return model


# ============================================================================================
# traiNNer-redux registration
# ============================================================================================

ARCH_REGISTRY.register()(FDATRD4)


@ARCH_REGISTRY.register()
def fdat_rd4_medium(**kw) -> FDATRD4:
    d = dict(
        num_in_ch=3,
        num_out_ch=3,
        scale=2,
        embed_dim=128,
        num_groups=5,
        depth_per_group=1,
        num_heads=4,
        split_size=(10, 30),
        num_dict_tokens=128,
        dict_pool=3,
        ffn_expansion_ratio=2.0,
        upsampler_mid_dim=64,
        stem_full_dim=16,
        group_block_pattern=["spatial", "spatial", "spatial", "dictionary"],
        drop_path_rate=0.1,
        layer_scale_init=0.1,
        slow_gain=DEFAULT_SLOW_GAIN,
        use_qk_wn=True,
        stem="unshuffle",
        resize_kernel="bicubic",
        bicubic_b=0.0,
        bicubic_c=0.5,
        lanczos_taps=3,
        use_checkpoint=False,
    )
    d.update(kw)
    return FDATRD4(**d)


@ARCH_REGISTRY.register()
def fdat_rd4(**kw) -> FDATRD4:
    return fdat_rd4_medium(**kw)


ARCH_REGISTRY._do_register("fdat-rd4", fdat_rd4_medium)
