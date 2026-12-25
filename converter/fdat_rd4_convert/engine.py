"""Direct strongly-typed TensorRT 11.x engine builder for FDAT-RD4 with embedded AOT Triton plugins.

Builds the INetworkDefinition directly in Python (avoiding TRT 11.2's ONNX parser Python-plugin
collision bug) with STRONGLY_TYPED BF16 or FP16 precision, TRT 11.x native FlashAttention
(add_attention_v2), and embedded PTX Triton plugins so the output .engine runs anywhere with
zero external plugin DLLs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import tensorrt as trt
import tensorrt.plugin as trtp
import torch

from . import aot_plugins
from .checkpoint import PreparedWeights, build_rope_2d_half, fold_state_dict, resize2x_weight_np

WORKSPACE_GIB = 4
OPTIMIZATION_LEVEL = 3


def make_logger(verbose: bool) -> trt.ILogger:
    shown = trt.ILogger.Severity.INFO if verbose else trt.ILogger.Severity.ERROR

    class _Logger(trt.ILogger):
        def __init__(self) -> None:
            trt.ILogger.__init__(self)

        def log(self, severity: trt.ILogger.Severity, message: str) -> None:
            if severity <= shown:
                print(f"TensorRT {severity.name.lower()}: {message}", flush=True)

    return _Logger()


class _NetBuilder:
    """Helper wrapping a strongly-typed TRT INetworkDefinition with weight keepalive."""

    def __init__(self, network: trt.INetworkDefinition, dtype: trt.DataType, pw: PreparedWeights) -> None:
        self.net = network
        self.dtype = dtype
        self.pw = pw
        self.keepalive: list[np.ndarray] = []

    def const_fp32(self, arr: np.ndarray, name: str = "") -> trt.ITensor:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.keepalive.append(a)
        w = trt.Weights(trt.float32, a.ctypes.data, a.size)
        layer = self.net.add_constant(a.shape, w)
        if name:
            layer.name = name
        return layer.get_output(0)

    def const_low(self, t: torch.Tensor, name: str = "") -> trt.ITensor:
        a = self.pw.cast_np(t)
        self.keepalive.append(a)
        w = trt.Weights(self.dtype, a.ctypes.data, a.size)
        layer = self.net.add_constant(tuple(t.shape), w)
        if name:
            layer.name = name
        return layer.get_output(0)

    def const_i64(self, vals: list[int] | tuple[int, ...], name: str = "") -> trt.ITensor:
        a = np.ascontiguousarray(vals, dtype=np.int64)
        self.keepalive.append(a)
        w = trt.Weights(trt.int64, a.ctypes.data, a.size)
        layer = self.net.add_constant(a.shape, w)
        if name:
            layer.name = name
        return layer.get_output(0)

    def cast(self, x: trt.ITensor, to_type: trt.DataType, name: str = "") -> trt.ITensor:
        layer = self.net.add_cast(x, to_type)
        if name:
            layer.name = name
        return layer.get_output(0)

    def shape_of(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_shape(x).get_output(0)

    def dim_of(self, shape_t: trt.ITensor, axis: int) -> trt.ITensor:
        idx = self.const_i64([axis])
        return self.net.add_gather(shape_t, idx, 0).get_output(0)

    def concat_i64(self, parts: list[trt.ITensor]) -> trt.ITensor:
        layer = self.net.add_concatenation(parts)
        layer.axis = 0
        return layer.get_output(0)

    def div_i64(self, a: trt.ITensor, divisor: int) -> trt.ITensor:
        d = self.const_i64([divisor])
        return self.net.add_elementwise(a, d, trt.ElementWiseOperation.FLOOR_DIV).get_output(0)

    def mul_i64(self, a: trt.ITensor, factor: int) -> trt.ITensor:
        f = self.const_i64([factor])
        return self.net.add_elementwise(a, f, trt.ElementWiseOperation.PROD).get_output(0)

    def sub_i64(self, a: trt.ITensor, val: int) -> trt.ITensor:
        v = self.const_i64([val])
        return self.net.add_elementwise(a, v, trt.ElementWiseOperation.SUB).get_output(0)

    def pixel_unshuffle(self, x: trt.ITensor, r: int, ch: int, name: str = "") -> trt.ITensor:
        # (1, ch, H, W) -> (1, ch, H//r, r, W//r, r) -> perm(0,1,3,5,2,4) -> (1, ch*r*r, H//r, W//r)
        s = self.shape_of(x)
        h_r = self.div_i64(self.dim_of(s, 2), r)
        w_r = self.div_i64(self.dim_of(s, 3), r)
        sh1 = self.net.add_shuffle(x)
        sh1.set_input(1, self.concat_i64([self.const_i64([1, ch]), h_r, self.const_i64([r]), w_r, self.const_i64([r])]))
        sh1.second_transpose = (0, 1, 3, 5, 2, 4)
        sh2 = self.net.add_shuffle(sh1.get_output(0))
        sh2.set_input(1, self.concat_i64([self.const_i64([1, ch * r * r]), h_r, w_r]))
        if name:
            sh1.name = f"{name}/sh1"
            sh2.name = f"{name}/sh2"
        return sh2.get_output(0)

    def pixel_shuffle(self, x: trt.ITensor, r: int, out_ch: int, name: str = "") -> trt.ITensor:
        # (1, out_ch*r*r, H, W) -> (1, out_ch, r, r, H, W) -> perm(0,1,4,2,5,3) -> (1, out_ch, H*r, W*r)
        s = self.shape_of(x)
        h = self.dim_of(s, 2)
        w = self.dim_of(s, 3)
        sh1 = self.net.add_shuffle(x)
        sh1.set_input(1, self.concat_i64([self.const_i64([1, out_ch, r, r]), h, w]))
        sh1.second_transpose = (0, 1, 4, 2, 5, 3)
        sh2 = self.net.add_shuffle(sh1.get_output(0))
        sh2.set_input(1, self.concat_i64([self.const_i64([1, out_ch]), self.mul_i64(h, r), self.mul_i64(w, r)]))
        if name:
            sh1.name = f"{name}/sh1"
            sh2.name = f"{name}/sh2"
        return sh2.get_output(0)

    def conv2d(
        self,
        x: trt.ITensor,
        weight: torch.Tensor | np.ndarray,
        bias: torch.Tensor | None = None,
        pad: int = 1,
        groups: int = 1,
        fp32: bool = False,
        name: str = "",
    ) -> trt.ITensor:
        if fp32:
            wa = np.ascontiguousarray(
                weight.detach().cpu().float().numpy() if isinstance(weight, torch.Tensor) else weight,
                dtype=np.float32,
            )
            self.keepalive.append(wa)
            wt = trt.Weights(trt.float32, wa.ctypes.data, wa.size)
            bt = trt.Weights()
            if bias is not None:
                ba = np.ascontiguousarray(bias.detach().cpu().float().numpy(), dtype=np.float32)
                self.keepalive.append(ba)
                bt = trt.Weights(trt.float32, ba.ctypes.data, ba.size)
            oc, _, kh, kw = wa.shape
        else:
            wa = self.pw.cast_np(weight)
            self.keepalive.append(wa)
            wt = trt.Weights(self.dtype, wa.ctypes.data, wa.size)
            bt = trt.Weights()
            if bias is not None:
                ba = self.pw.cast_np(bias)
                self.keepalive.append(ba)
                bt = trt.Weights(self.dtype, ba.ctypes.data, ba.size)
            oc, _, kh, kw = tuple(weight.shape)

        layer = self.net.add_convolution_nd(x, oc, (kh, kw), wt, bt)
        layer.padding_nd = (pad, pad)
        layer.num_groups = groups
        if name:
            layer.name = name
        return layer.get_output(0)

    def sym_pad_2d(self, x: trt.ITensor, r: int, ch: int, name: str = "sym_pad") -> trt.ITensor:
        """Exact half-sample symmetric pad (matches zimg / _sym_pad): [r-1..0, 0..n-1, n-1..n-r]."""
        # Axis 2 (H)
        s = self.shape_of(x)
        h = self.dim_of(s, 2)
        w = self.dim_of(s, 3)

        top = self.net.add_slice(x, (0, 0, r - 1, 0), (1, ch, r, 1), (1, 1, -1, 1))
        top.set_input(2, self.concat_i64([self.const_i64([1, ch, r]), w]))

        bot = self.net.add_slice(x, (0, 0, 0, 0), (1, ch, r, 1), (1, 1, -1, 1))
        bot.set_input(1, self.concat_i64([self.const_i64([0, 0]), self.sub_i64(h, 1), self.const_i64([0])]))
        bot.set_input(2, self.concat_i64([self.const_i64([1, ch, r]), w]))

        cat_h = self.net.add_concatenation([top.get_output(0), x, bot.get_output(0)])
        cat_h.axis = 2
        xh = cat_h.get_output(0)

        # Axis 3 (W)
        sh = self.shape_of(xh)
        hp = self.dim_of(sh, 2)

        left = self.net.add_slice(xh, (0, 0, 0, r - 1), (1, ch, 1, r), (1, 1, 1, -1))
        left.set_input(2, self.concat_i64([self.const_i64([1, ch]), hp, self.const_i64([r])]))

        right = self.net.add_slice(xh, (0, 0, 0, 0), (1, ch, 1, r), (1, 1, 1, -1))
        right.set_input(1, self.concat_i64([self.const_i64([0, 0, 0]), self.sub_i64(w, 1)]))
        right.set_input(2, self.concat_i64([self.const_i64([1, ch]), hp, self.const_i64([r])]))

        cat_w = self.net.add_concatenation([left.get_output(0), xh, right.get_output(0)])
        cat_w.axis = 3
        cat_w.name = name
        return cat_w.get_output(0)

    def reflect_pad_bottom_right(self, x: trt.ITensor, ch: int, h: int, w: int, mph: int, mpw: int) -> trt.ITensor:
        """Exact match to F.pad(x, (0, mpw, 0, mph), mode='reflect'|'replicate') for static H, W."""
        if mph == 0 and mpw == 0:
            return x
        replicate = (mph >= h) or (mpw >= w)
        mode = trt.SampleMode.CLAMP if replicate else trt.SampleMode.REFLECT
        sl = self.net.add_slice(x, (0, 0, 0, 0), (1, ch, h + mph, w + mpw), (1, 1, 1, 1))
        sl.mode = mode
        return sl.get_output(0)

    def attention(self, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor, name: str = "") -> trt.ITensor:
        att = self.net.add_attention_v2(
            q, k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE
        )
        att.decomposable = False
        if name:
            att.name = name
        return att.get_output(0)


def build_engine(
    pw: PreparedWeights,
    gpu: int = 0,
    fixed_hw: tuple[int, int] | None = None,
    profile_hw: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None,
    *,
    verbose: bool = False,
) -> bytes:
    """Build a standalone, strongly-typed TensorRT 11.x engine for FDAT-RD4 with embedded Triton PTX."""
    from cuda.bindings import runtime as cudart

    cfg = pw.cfg
    sd = fold_state_dict(pw.sd, cfg)
    precision = pw.precision

    if cfg["embed_dim"] != 128 or cfg["num_heads"] != 4 or tuple(cfg["split_size"]) != (10, 30):
        raise ValueError(
            f"AOT Triton kernels specialize FDAT-RD4 (embed_dim=128, num_heads=4, split_size=(10,30)); "
            f"got {cfg}"
        )
    ffn_hd = int(cfg.get("ffn_hd", round(cfg["embed_dim"] * cfg["ffn_expansion_ratio"])))
    if ffn_hd % 64 != 0:
        raise ValueError(f"ffn_hd must be a multiple of 64, got {ffn_hd}")
    planes = ffn_hd // 64
    dict_pool = int(cfg["dict_pool"])
    dict_tokens = int(cfg["num_dict_tokens"])
    stem_full_dim = int(cfg.get("stem_full_dim", 0))
    if (fixed_hw is None) == (profile_hw is None):
        raise ValueError("Provide exactly one of fixed_hw=(H, W) or profile_hw=((minH,minW),(optH,optW),(maxH,maxW))")

    (err,) = cudart.cudaSetDevice(gpu)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaSetDevice({gpu}) failed: {err}")

    sm = aot_plugins.device_sm()
    aot_plugins.register_all(
        precision, sm, planes=planes, dict_pool=dict_pool, dict_tokens=dict_tokens
    )
    ns = getattr(trtp.op, aot_plugins.NAMESPACE)

    trt_dtype = trt.bfloat16 if precision == "bf16" else trt.float16
    log = make_logger(verbose)
    builder = trt.Builder(log)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    nb = _NetBuilder(network, trt_dtype, pw)

    num_in_ch = cfg["num_in_ch"]
    num_out_ch = cfg["num_out_ch"]
    stem = cfg["stem"]
    pad_lr = 2 * math.lcm(*cfg["split_size"], dict_pool)  # 60 for (10,30) + pool 3 or 5

    # 1. Input
    if fixed_hw is not None:
        in_h, in_w = fixed_hw
        x_in = network.add_input("input", trt.float32, (1, num_in_ch, in_h, in_w))
    else:
        in_h, in_w = -1, -1
        x_in = network.add_input("input", trt.float32, (1, num_in_ch, -1, -1))

    # 2. Stem (+ optional full-res LR edge skip) + base_2x image residual skip
    if fixed_hw is not None:
        mph_lr = (pad_lr - in_h % pad_lr) % pad_lr
        mpw_lr = (pad_lr - in_w % pad_lr) % pad_lr
        x_lr_pad = nb.reflect_pad_bottom_right(x_in, num_in_ch, in_h, in_w, mph_lr, mpw_lr)
    else:
        x_lr_pad = x_in

    full_low: trt.ITensor | None = None
    x_lr_low: trt.ITensor | None = None
    if stem_full_dim > 0:
        x_lr_low = nb.cast(x_lr_pad, trt_dtype, name="stem_full/cast_low")
        full_pre = nb.conv2d(
            x_lr_low, sd["stem_full.weight"], sd["stem_full.bias"], pad=1, name="stem_full/conv"
        )
        full_act = network.add_plugin(getattr(ns, f"silu_{precision}")(full_pre))
        full_act.name = "stem_full/silu"
        full_low = full_act.get_output(0)

    if stem == "resize":
        rw = resize2x_weight_np(
            ch=num_in_ch,
            kernel=cfg.get("resize_kernel", "bicubic"),
            b=cfg.get("bicubic_b", 0.0),
            c=cfg.get("bicubic_c", 0.5),
            taps=cfg.get("lanczos_taps", 3),
        )
        r_tap = (rw.shape[-1] - 1) // 2
        xp = nb.sym_pad_2d(x_in, r_tap, num_in_ch, name="pre/sym_pad")
        y_pre = nb.conv2d(xp, rw, bias=None, pad=0, groups=num_in_ch, fp32=True, name="pre/conv")
        base_2x = nb.pixel_shuffle(y_pre, 2, num_in_ch, name="pre/ps2")
        if fixed_hw is not None:
            oh, ow = 2 * in_h, 2 * in_w
            pad_2x = 2 * pad_lr
            mph = (pad_2x - oh % pad_2x) % pad_2x
            mpw = (pad_2x - ow % pad_2x) % pad_2x
            x_stem_in = nb.reflect_pad_bottom_right(base_2x, num_in_ch, oh, ow, mph, mpw)
        else:
            x_stem_in = base_2x
        base_unsh = nb.cast(nb.pixel_unshuffle(x_stem_in, 4, num_in_ch, name="conv_first/pu4"), trt_dtype, name="stem/cast_low")
        if full_low is not None:
            full_unsh = nb.pixel_unshuffle(full_low, 2, stem_full_dim, name="stem_full/pu2")
            cat_l = network.add_concatenation([base_unsh, full_unsh])
            cat_l.axis = 1
            cat_l.name = "conv_first/cat"
            x_unsh_low = cat_l.get_output(0)
        else:
            x_unsh_low = base_unsh
    else:
        rs = network.add_resize(x_in)
        rs.resize_mode = trt.InterpolationMode.LINEAR
        rs.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        rs.scales = [1.0, 1.0, 2.0, 2.0]
        rs.name = "base_2x/bilinear"
        base_2x = rs.get_output(0)
        if full_low is not None:
            assert x_lr_low is not None
            cat_l = network.add_concatenation([x_lr_low, full_low])
            cat_l.axis = 1
            cat_l.name = "conv_first/cat"
            x_unsh_low = nb.pixel_unshuffle(
                cat_l.get_output(0), 2, num_in_ch + stem_full_dim, name="conv_first/pu2"
            )
        else:
            x_unsh = nb.pixel_unshuffle(x_lr_pad, 2, num_in_ch, name="conv_first/pu2")
            x_unsh_low = nb.cast(x_unsh, trt_dtype, name="stem/cast_low")

    x_shallow = nb.conv2d(
        x_unsh_low, sd["conv_first.1.weight"], sd["conv_first.1.bias"], pad=1, name="conv_first/conv"
    )

    # Transpose (1, 128, H, W) -> (1, H, W, 128) ONCE for the entire 16-block trunk
    to_nhwc = network.add_shuffle(x_shallow)
    to_nhwc.first_transpose = (0, 2, 3, 1)
    to_nhwc.name = "trunk/to_nhwc"
    x_seq = to_nhwc.get_output(0)

    # Precompute shared 2D RoPE cos/sin tables for (10, 30) and (30, 10)
    cos_10_30, sin_10_30 = build_rope_2d_half(10, 30, 32, theta=100.0)
    cos_30_10, sin_30_10 = build_rope_2d_half(30, 10, 32, theta=100.0)
    rope_tables = [
        (nb.const_fp32(cos_10_30, "rope/cos_10_30"), nb.const_fp32(sin_10_30, "rope/sin_10_30")),
        (nb.const_fp32(cos_30_10, "rope/cos_30_10"), nb.const_fp32(sin_30_10, "rope/sin_30_10")),
    ]

    scale = 32.0 ** -0.5
    num_groups = cfg["num_groups"]
    pattern = cfg["group_block_pattern"]
    ad = cfg["depth_per_group"] * len(pattern)
    sp = 0

    # 3. 16-block AOT-Triton + TRT FlashAttention trunk (ZERO NCHW transposes, ZERO standalone RMSNorms)
    for g in range(num_groups):
        g_res = x_seq
        for b in range(ad):
            pfx = f"groups.{g}.blocks.{b}"
            btype = pattern[b % len(pattern)]

            rms1_w = nb.const_fp32(sd[f"{pfx}.n1.weight"].float().numpy(), f"{pfx}/rms1_w")
            rms2_w = nb.const_fp32(sd[f"{pfx}.n2.weight"].float().numpy(), f"{pfx}/rms2_w")
            ls1 = sd[f"{pfx}.ls1"].float()
            ls2 = sd[f"{pfx}.ls2"].float()

            # Fold LayerScale ls1 into attn.proj and rearrange (128, 128) -> (4, 32, 128)
            wp_folded = (sd[f"{pfx}.attn.proj.weight"].float() * ls1[:, None]).t().contiguous().reshape(4, 32, 128)
            bp_folded = (sd[f"{pfx}.attn.proj.bias"].float() * ls1).contiguous()
            wp_t = nb.const_low(wp_folded, f"{pfx}/wp")
            bp_t = nb.const_fp32(bp_folded.numpy(), f"{pfx}/bp")

            # FFN fc1 split into planar (planes, 128, 64) u and (planes, 128, 64) v
            wfc1 = sd[f"{pfx}.ffn.fc1.weight"].float()  # (2*ffn_hd, 128)
            wfc1_u = nb.const_low(wfc1[:ffn_hd].reshape(planes, 64, 128).permute(0, 2, 1).contiguous(), f"{pfx}/wfc1_u")
            wfc1_v = nb.const_low(wfc1[ffn_hd:].reshape(planes, 64, 128).permute(0, 2, 1).contiguous(), f"{pfx}/wfc1_v")

            # DWConv (ffn_hd, 1, 3, 3) -> planar (planes, 9, 64) FP32
            dw_w = sd[f"{pfx}.ffn.dwconv.weight"].float().reshape(planes, 64, 9).permute(0, 2, 1).contiguous()
            dw_w_t = nb.const_fp32(dw_w.numpy(), f"{pfx}/dw_w")

            # Fold LayerScale ls2 into ffn.fc2: (128, ffn_hd) -> planar (planes, 64, 128)
            wfc2_folded = (sd[f"{pfx}.ffn.fc2.weight"].float() * ls2[:, None]).t().contiguous().reshape(planes, 64, 128)
            wfc2_t = nb.const_low(wfc2_folded, f"{pfx}/wfc2")

            if btype == "spatial":
                phase = sp % 4
                sp += 1
                cos_t, sin_t = rope_tables[phase % 2]

                # Split qkv (384, 128):
                #   wq1, wq2: (128, 64) = [h0_re..h3_re] and [h0_im..h3_im], pre-scaled by 32^-0.5
                #   wk1, wk2: (128, 64)
                #   wv:       (128, 128) = [h0..h3]
                wqkv = sd[f"{pfx}.attn.qkv.weight"].float()  # (384, 128)
                wq_h = (wqkv[:128] * scale).reshape(4, 32, 128)
                wq1 = wq_h[:, :16, :].reshape(64, 128).t().contiguous()
                wq2 = wq_h[:, 16:, :].reshape(64, 128).t().contiguous()
                wk_h = wqkv[128:256].reshape(4, 32, 128)
                wk1 = wk_h[:, :16, :].reshape(64, 128).t().contiguous()
                wk2 = wk_h[:, 16:, :].reshape(64, 128).t().contiguous()
                wv = wqkv[256:].t().contiguous()

                qkv_layer = network.add_plugin(
                    getattr(ns, f"window_qkv_rope_p{phase}_{precision}")(
                        x_seq, rms1_w,
                        nb.const_low(wq1, f"{pfx}/wq1"),
                        nb.const_low(wq2, f"{pfx}/wq2"),
                        nb.const_low(wk1, f"{pfx}/wk1"),
                        nb.const_low(wk2, f"{pfx}/wk2"),
                        nb.const_low(wv, f"{pfx}/wv"),
                        cos_t, sin_t,
                    )
                )
                qkv_layer.name = f"{pfx}/window_qkv_rope"
                q_t, k_t, v_t = qkv_layer.get_output(0), qkv_layer.get_output(1), qkv_layer.get_output(2)

                att_out = nb.attention(q_t, k_t, v_t, name=f"{pfx}/flash_attn")

                up_layer = network.add_plugin(
                    getattr(ns, f"unwindow_proj_fc1_p{phase}_pl{planes}_{precision}")(
                        att_out, x_seq, wp_t, bp_t, rms2_w, wfc1_u, wfc1_v
                    )
                )
                up_layer.name = f"{pfx}/unwindow_proj_fc1"
                new_res, u_t, sv_t = up_layer.get_output(0), up_layer.get_output(1), up_layer.get_output(2)
            else:
                # Pooled Dictionary Cross-Attention (dict_pool x dict_pool, dict_tokens)
                d_raw = sd[f"{pfx}.attn.dictionary"].float()  # (dict_tokens, 128)
                d_q_scaled = (d_raw * scale).reshape(1, dict_tokens, 4, 32).permute(0, 2, 1, 3).contiguous()
                d_raw_t = nb.const_fp32(d_raw.numpy(), f"{pfx}/d_raw")
                d_q_t = nb.const_low(d_q_scaled, f"{pfx}/d_q")

                wrkv = sd[f"{pfx}.attn.r_kv.weight"].float()  # (256, 128)
                wrk = wrkv[:128].t().contiguous()
                wrv = wrkv[128:].t().contiguous()

                weq = (sd[f"{pfx}.attn.e_q.weight"].float() * scale).t().contiguous()

                wekv = sd[f"{pfx}.attn.e_kv.weight"].float()  # (256, 128)
                wek = wekv[:128].reshape(4, 32, 128).permute(0, 2, 1).contiguous()
                wev = wekv[128:].reshape(4, 32, 128).permute(0, 2, 1).contiguous()
                dnorm_w = nb.const_fp32(sd[f"{pfx}.attn.d_norm.weight"].float().numpy(), f"{pfx}/dnorm_w")

                eq_layer = network.add_plugin(
                    getattr(ns, f"rmsnorm_eq_{precision}")(x_seq, rms1_w, nb.const_low(weq, f"{pfx}/weq"))
                )
                eq_layer.name = f"{pfx}/rmsnorm_eq"
                eq_t = eq_layer.get_output(0)

                rkv_layer = network.add_plugin(
                    getattr(ns, f"rmsnorm_pool{dict_pool}x{dict_pool}_rkv_{precision}")(
                        x_seq, rms1_w, nb.const_low(wrk, f"{pfx}/wrk"), nb.const_low(wrv, f"{pfx}/wrv")
                    )
                )
                rkv_layer.name = f"{pfx}/rmsnorm_pool_rkv"
                rk_t, rv_t = rkv_layer.get_output(0), rkv_layer.get_output(1)

                read_out = nb.attention(d_q_t, rk_t, rv_t, name=f"{pfx}/dict_read_attn")

                ekv_layer = network.add_plugin(
                    getattr(ns, f"dict_dnorm_ekv_n{dict_tokens}_{precision}")(
                        d_raw_t, read_out, dnorm_w,
                        nb.const_low(wek, f"{pfx}/wek"), nb.const_low(wev, f"{pfx}/wev"),
                    )
                )
                ekv_layer.name = f"{pfx}/dict_dnorm_ekv"
                ek_t, ev_t = ekv_layer.get_output(0), ekv_layer.get_output(1)

                exp_out = nb.attention(eq_t, ek_t, ev_t, name=f"{pfx}/dict_expand_attn")

                fp_layer = network.add_plugin(
                    getattr(ns, f"flat_proj_fc1_pl{planes}_{precision}")(
                        exp_out, x_seq, wp_t, bp_t, rms2_w, wfc1_u, wfc1_v
                    )
                )
                fp_layer.name = f"{pfx}/flat_proj_fc1"
                new_res, u_t, sv_t = fp_layer.get_output(0), fp_layer.get_output(1), fp_layer.get_output(2)

            # FFN DWConv3x3 + SwiGLU + fc2 + residual (+ legacy v2 group residual on last block of group)
            if b == ad - 1 and int(cfg.get("rd4_version", 3)) <= 2:
                ffn_layer = network.add_plugin(
                    getattr(ns, f"dwconv_fc2_res_group_pl{planes}_{precision}")(
                        u_t, sv_t, new_res, g_res, dw_w_t, wfc2_t
                    )
                )
                ffn_layer.name = f"{pfx}/dwconv_fc2_res_group"
            else:
                ffn_layer = network.add_plugin(
                    getattr(ns, f"dwconv_fc2_res_pl{planes}_{precision}")(
                        u_t, sv_t, new_res, dw_w_t, wfc2_t
                    )
                )
                ffn_layer.name = f"{pfx}/dwconv_fc2_res"
            x_seq = ffn_layer.get_output(0)

    # 4. Tail: NHWC -> NCHW -> conv_after + x_shallow -> PixelShuffle4x -> FP32 + base_2x
    to_nchw = network.add_shuffle(x_seq)
    to_nchw.first_transpose = (0, 3, 1, 2)
    to_nchw.name = "trunk/to_nchw"

    x_deep = nb.conv2d(to_nchw.get_output(0), sd["conv_after.weight"], bias=None, pad=1, name="conv_after")
    x_body = network.add_elementwise(x_deep, x_shallow, trt.ElementWiseOperation.SUM).get_output(0)

    u1 = nb.conv2d(x_body, sd["upsampler.conv1.weight"], sd["upsampler.conv1.bias"], pad=1, name="upsampler/conv1")
    if full_low is not None:
        u1_act_layer = network.add_plugin(getattr(ns, f"ps2_silu_cat_{precision}")(u1, full_low))
        u1_act_layer.name = "upsampler/ps1_silu_cat"
    else:
        u1_act_layer = network.add_plugin(getattr(ns, f"ps2_silu_{precision}")(u1))
        u1_act_layer.name = "upsampler/ps1_silu"
    u1_act = u1_act_layer.get_output(0)

    u2 = nb.conv2d(u1_act, sd["upsampler.conv2.weight"], sd["upsampler.conv2.bias"], pad=1, name="upsampler/conv2")
    out_layer = network.add_plugin(getattr(ns, f"ps2_crop_add_fp32_{precision}")(u2, base_2x))
    out_layer.name = "upsampler/ps2_crop_add_fp32"
    output = out_layer.get_output(0)
    output.name = "output"
    network.mark_output(output)

    # 5. Builder config (matching Rift73/DUAL's high-throughput TRT 11 policy)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = OPTIMIZATION_LEVEL
    config.tiling_optimization_level = trt.TilingOptimizationLevel.NONE
    config.max_aux_streams = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_GIB << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_timing_cache(config.create_timing_cache(b""), ignore_mismatch=False)

    if profile_hw is not None:
        prof = builder.create_optimization_profile()
        prof.set_shape("input", *((1, num_in_ch, h, w) for h, w in profile_hw))
        config.add_optimization_profile(prof)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build the FDAT-RD4 engine (see errors above).")
    return bytes(plan)
