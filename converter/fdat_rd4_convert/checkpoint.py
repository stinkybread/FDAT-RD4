"""Checkpoint loader, FDAT-RD4 config detection, and export-time weight folding."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Reuse the standalone FDAT-RD4 definitions from traiNNer-redux/scripts/fdat_rd4 if present,
# or embed minimal self-contained copies here.
RD4_META_KEY = "MetaFDATRD4"
RD4_VERSION = 3
STEMS = ("resize", "unshuffle")
RESIZE_META_KEY = "pre.MetaResize"
RESIZE_KERNELS = ("bicubic", "spline16", "spline36", "spline64", "lanczos")
RESIZE_ALIASES = {"mitchell": ("bicubic", 1 / 3, 1 / 3), "catmull_rom": ("bicubic", 0.0, 0.5)}


def resolve_resize(kernel="bicubic", b=0.0, c=0.5, taps=3):
    if kernel in RESIZE_ALIASES:
        kernel, b, c = RESIZE_ALIASES[kernel]
    if kernel not in RESIZE_KERNELS:
        raise ValueError(f"resize kernel must be one of {RESIZE_KERNELS + tuple(RESIZE_ALIASES)}, got {kernel!r}")
    if kernel == "lanczos":
        if int(taps) != taps or not 1 <= taps <= 8:
            raise ValueError(f"lanczos taps must be 1..8, got {taps}")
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


def resize2x_weight_np(ch=3, kernel="bicubic", b=0.0, c=0.5, taps=3) -> np.ndarray:
    kernel, b, c, taps = resolve_resize(kernel, b, c, taps)
    r, k = _resize_kernel(kernel, b, c, taps)
    ph = torch.tensor([[k(o - p) for o in range(-r, r + 1)] for p in (-0.25, 0.25)], dtype=torch.float64)
    ph = ph / ph.sum(1, keepdim=True)
    w = torch.einsum("ai,bj->abij", ph, ph).reshape(4, 1, 2 * r + 1, 2 * r + 1)
    return w.repeat(ch, 1, 1, 1).float().numpy()


def resize_kwargs_from_meta(t: torch.Tensor) -> dict[str, Any]:
    t = t.detach().float().flatten().cpu()
    if t.numel() == 3:
        t = torch.tensor([float(t[0]), 0.0, float(t[1]), float(t[2])], dtype=torch.float32)
    kernel = RESIZE_KERNELS[int(round(float(t[1])))]
    if kernel == "lanczos":
        return dict(resize_kernel=kernel, bicubic_b=0.0, bicubic_c=0.0, lanczos_taps=int(round(float(t[2]))))
    b, c = float(t[2]), float(t[3])
    for _, ab, ac in RESIZE_ALIASES.values():
        if abs(b - ab) < 1e-6 and abs(c - ac) < 1e-6:
            b, c = ab, ac
    return dict(resize_kernel=kernel, bicubic_b=b, bicubic_c=c, lanczos_taps=3)


def build_rope_2d_half(wh: int, ww: int, head_dim: int = 32, theta: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (cos, sin) of shape (wh*ww, head_dim//2) in FP32 for our in-register RoPE kernel."""
    qdim = head_dim // 4
    inv_freq = 1.0 / (theta ** (torch.arange(0, qdim, dtype=torch.float32) / qdim))
    ys = torch.arange(wh, dtype=torch.float32)
    xs = torch.arange(ww, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ay = gy.reshape(-1, 1) * inv_freq[None, :]
    ax = gx.reshape(-1, 1) * inv_freq[None, :]
    angles = torch.cat([ay, ax], dim=-1)  # (N, 16)
    return angles.cos().contiguous().numpy(), angles.sin().contiguous().numpy()


def load_state_dict(path: Path, state_key: str | None = None) -> dict[str, torch.Tensor]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"{path.name} does not contain a state dict")
    if state_key is not None:
        if state_key not in obj:
            raise ValueError(f"{path.name} has no key {state_key!r}; keys: {list(obj.keys())}")
        obj = obj[state_key]
    else:
        for k in ("params_ema", "params", "state_dict", "model"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def detect_config(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    if RD4_META_KEY not in sd:
        raise ValueError(f"Not an FDAT-RD4 checkpoint (missing {RD4_META_KEY})")
    meta = sd[RD4_META_KEY].detach().float().flatten().cpu()
    if meta.numel() < 7:
        raise ValueError(f"Malformed {RD4_META_KEY} of length {meta.numel()}")
    stem = STEMS[int(round(float(meta[1])))]
    version = int(round(float(meta[2])))
    if version > RD4_VERSION:
        raise ValueError(f"Checkpoint RD4 version {version} > supported {RD4_VERSION}")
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
        ffn_hd=ffn_hd,
        upsampler_mid_dim=upsampler_mid_dim,
        stem_full_dim=stem_full_dim,
        slow_gain=slow_gain,
        use_qk_wn=use_qk_wn,
        rd4_version=version,
        group_block_pattern=types[:period],
        stem=stem,
    )
    if stem == "resize":
        rmeta = sd.get(RESIZE_META_KEY)
        cfg.update(resize_kwargs_from_meta(rmeta) if rmeta is not None else {})
    return cfg


def _fold_row_wn(w: torch.Tensor, gain: torch.Tensor, gain_scale: float, n_rows: int) -> torch.Tensor:
    wf = w.detach().float().clone()
    g = gain.detach().float() * gain_scale
    wf[:n_rows] = wf[:n_rows] * (g / torch.linalg.vector_norm(wf[:n_rows], dim=1).clamp_min(1e-6)).unsqueeze(1)
    return wf


def fold_state_dict(sd: dict[str, torch.Tensor], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Return a copy of `sd` with SlowGain x4 and per-row Q/K WeightNorm losslessly folded."""
    out = {k: v.detach().cpu().float().clone() for k, v in sd.items()}
    sg = float(cfg.get("slow_gain", 1.0))
    dim = int(cfg["embed_dim"])

    if sg != 1.0:
        if "stem_full.weight" in out:
            out["stem_full.weight"].mul_(sg)
        for k in list(out.keys()):
            if k.endswith((".n1.weight", ".n2.weight", ".attn.d_norm.weight", ".ffn.dwconv.weight")):
                out[k].mul_(sg)

    for k in list(out.keys()):
        if k.endswith(".attn.qkv_wn_gain"):
            wk = k.replace(".qkv_wn_gain", ".qkv.weight")
            out[wk] = _fold_row_wn(out[wk], out.pop(k), sg, dim * 2)
        elif k.endswith(".attn.rk_wn_gain"):
            wk = k.replace(".rk_wn_gain", ".r_kv.weight")
            out[wk] = _fold_row_wn(out[wk], out.pop(k), sg, dim)
        elif k.endswith(".attn.eq_wn_gain"):
            wk = k.replace(".eq_wn_gain", ".e_q.weight")
            out[wk] = _fold_row_wn(out[wk], out.pop(k), sg, dim)
        elif k.endswith(".attn.ek_wn_gain"):
            wk = k.replace(".ek_wn_gain", ".e_kv.weight")
            out[wk] = _fold_row_wn(out[wk], out.pop(k), sg, dim)
    return out


@dataclass
class PreparedWeights:
    """Export-folded weights ready for the strongly-typed TRT 11.2 + Triton AOT engine builder."""
    cfg: dict[str, Any]
    sd: dict[str, torch.Tensor]
    precision: str  # "bf16" or "fp16"

    def cast_np(self, t: torch.Tensor) -> np.ndarray:
        """Convert tensor to uint16 raw storage for BF16 or float16 numpy array for FP16."""
        t = t.detach().cpu().contiguous()
        if self.precision == "bf16":
            return t.to(torch.bfloat16).view(torch.uint16).numpy().copy()
        return t.to(torch.float16).numpy().copy()

    def fp32_np(self, t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().float().contiguous().numpy().copy()
