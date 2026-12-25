"""TensorRT 11.x AOT Python plugins (tensorrt.plugin) for FDAT-RD4's zero-spill Triton kernels."""
from __future__ import annotations

import typing
from functools import cache
from typing import Any, Callable, Tuple, TypeVar, Union

import tensorrt.plugin as trtp
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from . import kernels as K

NAMESPACE = "fdat_rd4"
MAX_SHARED = 49152
OPTIONS = {"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False}
OPTIONS_W8 = {"num_warps": 8, "num_stages": 2, "enable_fp_fusion": False}
OPTIONS_1STAGE = {"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False}
EPS = 1e-5

Launch = Tuple[
    Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymIntExprs
]
Size = Union[int, trtp.ShapeExpr]
F = TypeVar("F", bound=Callable[..., Any])

SPATIAL_PHASES = (
    (10, 30, 0, 0),
    (30, 10, 0, 0),
    (10, 30, 5, 15),
    (30, 10, 15, 5),
)


def resolved(fn: F) -> F:
    fn.__annotations__ = typing.get_type_hints(fn)
    return fn


def device_sm() -> int:
    from cuda.bindings import runtime as cudart

    err, dev = cudart.cudaGetDevice()
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGetDevice failed: {err}")
    err, props = cudart.cudaGetDeviceProperties(dev)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGetDeviceProperties failed: {err}")
    return props.major * 10 + props.minor


def compile_kernel(
    fn: Any,
    pointers: dict[str, str],
    constants: dict[str, Any],
    sm: int,
    options: dict[str, Any] = OPTIONS,
) -> Any:
    signature = {**pointers, **dict.fromkeys(constants, "constexpr")}
    aligned = {
        (fn.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, kind in pointers.items()
        if kind.startswith("*")
    }
    compiled = triton.compile(
        ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=aligned),
        target=GPUTarget("cuda", sm, 32),
        options=options,
    )
    meta = compiled.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError(f"{fn.__name__} requires Triton scratch memory (unsupported in TRT AOT)")
    if meta.shared > MAX_SHARED:
        if options.get("num_stages", 1) > 1:
            return compile_kernel(fn, pointers, constants, sm, OPTIONS_1STAGE)
        raise RuntimeError(
            f"{fn.__name__} requires {meta.shared} B shared memory > TRT AOT limit {MAX_SHARED} B"
        )
    return compiled


def kernel_launch(
    compiled: Any, grid: tuple[Size, Size, Size], extra: list[Size] | None = None
) -> Launch:
    params = trtp.KernelLaunchParams()
    params.grid_x, params.grid_y, params.grid_z = grid
    params.block_x = compiled.metadata.num_warps * 32
    params.shared_mem = compiled.metadata.shared
    extra_args = trtp.SymIntExprs(len(extra or []))
    for i, val in enumerate(extra or []):
        extra_args[i] = trtp.SymInt32(val)
    return compiled.metadata.name, compiled.asm["ptx"], params, extra_args


@cache
def register_all(
    precision: str, sm: int, planes: int = 4, dict_pool: int = 3, dict_tokens: int = 128
) -> None:
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"precision must be 'bf16' or 'fp16', got {precision!r}")
    if dict_tokens % 64 != 0:
        raise ValueError(f"num_dict_tokens must be a multiple of 64, got {dict_tokens}")
    pt = "*bf16" if precision == "bf16" else "*fp16"
    out_bf16 = 1 if precision == "bf16" else 0
    sfx = precision

    _reg_shared(pt, out_bf16, sfx, sm)
    _reg_planar_ops(pt, out_bf16, sfx, sm, planes)
    _reg_rmsnorm_pool_rkv(pt, out_bf16, sfx, sm, dict_pool)
    _reg_dict_dnorm_ekv(pt, out_bf16, sfx, sm, dict_tokens)


@cache
def _reg_shared(pt: str, out_bf16: int, sfx: str, sm: int) -> None:
    for phase_idx, (wh, ww, sh, sw) in enumerate(SPATIAL_PHASES):
        _reg_spatial_qkv(phase_idx, wh, ww, sh, sw, pt, out_bf16, sfx, sm)
    _reg_rmsnorm_eq(pt, out_bf16, sfx, sm)
    _reg_silu(pt, out_bf16, sfx, sm)
    _reg_ps2_silu(pt, out_bf16, sfx, sm)
    _reg_ps2_silu_cat(pt, out_bf16, sfx, sm)
    _reg_ps2_crop_add_fp32(pt, sfx, sm)


@cache
def _reg_planar_ops(pt: str, out_bf16: int, sfx: str, sm: int, planes: int) -> None:
    for phase_idx, (wh, ww, sh, sw) in enumerate(SPATIAL_PHASES):
        _reg_unwindow_proj_fc1(phase_idx, wh, ww, sh, sw, pt, out_bf16, sfx, sm, planes)
    _reg_flat_proj_fc1(pt, out_bf16, sfx, sm, planes)
    _reg_dwconv_fc2_res(pt, out_bf16, sfx, sm, planes, group_res=False)
    _reg_dwconv_fc2_res(pt, out_bf16, sfx, sm, planes, group_res=True)


def _reg_spatial_qkv(
    phase_idx: int, wh: int, ww: int, sh: int, sw: int,
    pt: str, out_bf16: int, sfx: str, sm: int,
) -> None:
    n_tok = wh * ww
    bm = 32
    op_qkv = f"{NAMESPACE}::window_qkv_rope_p{phase_idx}_{sfx}"
    kern_qkv = compile_kernel(
        K.window_qkv_rope_kernel,
        {
            "x_ptr": pt, "rms_w_ptr": "*fp32",
            "wq1_ptr": pt, "wq2_ptr": pt,
            "wk1_ptr": pt, "wk2_ptr": pt,
            "wv_ptr": pt,
            "cos_ptr": "*fp32", "sin_ptr": "*fp32",
            "H": "i32", "W": "i32", "nw_x": "i32",
            "q_ptr": pt, "k_ptr": pt, "v_ptr": pt,
        },
        {"WH": wh, "WW": ww, "SH": sh, "SW": sw, "N_TOK": n_tok, "EPS": EPS, "OUT_BF16": out_bf16, "BM": bm},
        sm,
    )

    @trtp.register(op_qkv)
    @resolved
    def _qkv_shape(
        x: trtp.TensorDesc, rms_w: trtp.TensorDesc,
        wq1: trtp.TensorDesc, wq2: trtp.TensorDesc,
        wk1: trtp.TensorDesc, wk2: trtp.TensorDesc,
        wv: trtp.TensorDesc,
        cos: trtp.TensorDesc, sin: trtp.TensorDesc,
    ) -> tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
        h = x.shape_expr[1]
        w = x.shape_expr[2]
        hp = (h + wh) if sh > 0 else h
        wp = (w + ww) if sw > 0 else w
        nw = (hp // wh) * (wp // ww)
        out = trtp.from_shape_expr((nw, 4, n_tok, 32), x.dtype)
        return out, out.like(), out.like()

    @trtp.aot_impl(op_qkv)
    @resolved
    def _qkv_launch(
        x: trtp.TensorDesc, rms_w: trtp.TensorDesc,
        wq1: trtp.TensorDesc, wq2: trtp.TensorDesc,
        wk1: trtp.TensorDesc, wk2: trtp.TensorDesc,
        wv: trtp.TensorDesc,
        cos: trtp.TensorDesc, sin: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc],
        tactic: int,
    ) -> Launch:
        h = x.shape_expr[1]
        w = x.shape_expr[2]
        hp = (h + wh) if sh > 0 else h
        wp = (w + ww) if sw > 0 else w
        nw_x = wp // ww
        nw = (hp // wh) * nw_x
        return kernel_launch(kern_qkv, (nw, (n_tok + bm - 1) // bm, 1), [h, w, nw_x])


def _reg_unwindow_proj_fc1(
    phase_idx: int, wh: int, ww: int, sh: int, sw: int,
    pt: str, out_bf16: int, sfx: str, sm: int, planes: int,
) -> None:
    n_tok = wh * ww
    bm = 32
    op_up = f"{NAMESPACE}::unwindow_proj_fc1_p{phase_idx}_pl{planes}_{sfx}"
    kern_up = compile_kernel(
        K.unwindow_proj_res_norm_fc1_kernel,
        {
            "attn_ptr": pt, "res_ptr": pt,
            "wp_ptr": pt, "bp_ptr": "*fp32", "rms2_w_ptr": "*fp32",
            "wfc1_u_ptr": pt, "wfc1_v_ptr": pt,
            "H": "i32", "W": "i32", "nw_x": "i32",
            "new_res_ptr": pt, "u_ptr": pt, "sv_ptr": pt,
        },
        {
            "WH": wh, "WW": ww, "SH": sh, "SW": sw, "N_TOK": n_tok,
            "EPS": EPS, "OUT_BF16": out_bf16, "BM": bm, "PLANES": planes,
        },
        sm,
    )

    @trtp.register(op_up)
    @resolved
    def _up_shape(
        attn: trtp.TensorDesc, res: trtp.TensorDesc,
        wp: trtp.TensorDesc, bp: trtp.TensorDesc, rms2_w: trtp.TensorDesc,
        wfc1_u: trtp.TensorDesc, wfc1_v: trtp.TensorDesc,
    ) -> tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
        h = res.shape_expr[1]
        w = res.shape_expr[2]
        u = trtp.from_shape_expr((planes, h, w, 64), res.dtype)
        return res.like(), u, u.like()

    @trtp.aot_impl(op_up)
    @resolved
    def _up_launch(
        attn: trtp.TensorDesc, res: trtp.TensorDesc,
        wp: trtp.TensorDesc, bp: trtp.TensorDesc, rms2_w: trtp.TensorDesc,
        wfc1_u: trtp.TensorDesc, wfc1_v: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc],
        tactic: int,
    ) -> Launch:
        h = res.shape_expr[1]
        w = res.shape_expr[2]
        wp_dim = (w + ww) if sw > 0 else w
        nw_x = wp_dim // ww
        hw = h * w
        return kernel_launch(kern_up, (trtp.cdiv(hw, bm), 1, 1), [h, w, nw_x])


def _reg_flat_proj_fc1(pt: str, out_bf16: int, sfx: str, sm: int, planes: int) -> None:
    bm = 32
    op = f"{NAMESPACE}::flat_proj_fc1_pl{planes}_{sfx}"
    kern = compile_kernel(
        K.flat_proj_res_norm_fc1_kernel,
        {
            "attn_ptr": pt, "res_ptr": pt,
            "wp_ptr": pt, "bp_ptr": "*fp32", "rms2_w_ptr": "*fp32",
            "wfc1_u_ptr": pt, "wfc1_v_ptr": pt,
            "HW": "i32",
            "new_res_ptr": pt, "u_ptr": pt, "sv_ptr": pt,
        },
        {"EPS": EPS, "OUT_BF16": out_bf16, "BM": bm, "PLANES": planes},
        sm,
    )

    @trtp.register(op)
    @resolved
    def _shape(
        attn: trtp.TensorDesc, res: trtp.TensorDesc,
        wp: trtp.TensorDesc, bp: trtp.TensorDesc, rms2_w: trtp.TensorDesc,
        wfc1_u: trtp.TensorDesc, wfc1_v: trtp.TensorDesc,
    ) -> tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
        h = res.shape_expr[1]
        w = res.shape_expr[2]
        u = trtp.from_shape_expr((planes, h, w, 64), res.dtype)
        return res.like(), u, u.like()

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        attn: trtp.TensorDesc, res: trtp.TensorDesc,
        wp: trtp.TensorDesc, bp: trtp.TensorDesc, rms2_w: trtp.TensorDesc,
        wfc1_u: trtp.TensorDesc, wfc1_v: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc],
        tactic: int,
    ) -> Launch:
        hw = res.shape_expr[1] * res.shape_expr[2]
        return kernel_launch(kern, (trtp.cdiv(hw, bm), 1, 1), [hw])


def _reg_dwconv_fc2_res(pt: str, out_bf16: int, sfx: str, sm: int, planes: int, group_res: bool) -> None:
    tw = 64
    if not group_res:
        op = f"{NAMESPACE}::dwconv_fc2_res_pl{planes}_{sfx}"
        kern = compile_kernel(
            K.dwconv3x3_swiglu_fc2_res_kernel,
            {
                "u_ptr": pt, "sv_ptr": pt, "res_ptr": pt,
                "dw_w_ptr": "*fp32", "wfc2_ptr": pt,
                "H": "i32", "W": "i32", "out_ptr": pt,
            },
            {"OUT_BF16": out_bf16, "TW": tw, "PLANES": planes},
            sm,
            OPTIONS_W8,
        )

        @trtp.register(op)
        @resolved
        def _shape(
            u: trtp.TensorDesc, sv: trtp.TensorDesc, res: trtp.TensorDesc,
            dw_w: trtp.TensorDesc, wfc2: trtp.TensorDesc,
        ) -> trtp.TensorDesc:
            return res.like()

        @trtp.aot_impl(op)
        @resolved
        def _launch(
            u: trtp.TensorDesc, sv: trtp.TensorDesc, res: trtp.TensorDesc,
            dw_w: trtp.TensorDesc, wfc2: trtp.TensorDesc,
            outputs: tuple[trtp.TensorDesc], tactic: int,
        ) -> Launch:
            h, w = res.shape_expr[1], res.shape_expr[2]
            return kernel_launch(kern, (trtp.cdiv(w, tw), h, 1), [h, w])
    else:
        op = f"{NAMESPACE}::dwconv_fc2_res_group_pl{planes}_{sfx}"
        kern = compile_kernel(
            K.dwconv3x3_swiglu_fc2_res_group_kernel,
            {
                "u_ptr": pt, "sv_ptr": pt, "res_ptr": pt, "gres_ptr": pt,
                "dw_w_ptr": "*fp32", "wfc2_ptr": pt,
                "H": "i32", "W": "i32", "out_ptr": pt,
            },
            {"OUT_BF16": out_bf16, "TW": tw, "PLANES": planes},
            sm,
            OPTIONS_W8,
        )

        @trtp.register(op)
        @resolved
        def _shape_g(
            u: trtp.TensorDesc, sv: trtp.TensorDesc, res: trtp.TensorDesc, gres: trtp.TensorDesc,
            dw_w: trtp.TensorDesc, wfc2: trtp.TensorDesc,
        ) -> trtp.TensorDesc:
            return res.like()

        @trtp.aot_impl(op)
        @resolved
        def _launch_g(
            u: trtp.TensorDesc, sv: trtp.TensorDesc, res: trtp.TensorDesc, gres: trtp.TensorDesc,
            dw_w: trtp.TensorDesc, wfc2: trtp.TensorDesc,
            outputs: tuple[trtp.TensorDesc], tactic: int,
        ) -> Launch:
            h, w = res.shape_expr[1], res.shape_expr[2]
            return kernel_launch(kern, (trtp.cdiv(w, tw), h, 1), [h, w])


def _reg_rmsnorm_eq(pt: str, out_bf16: int, sfx: str, sm: int) -> None:
    bm = 32
    op = f"{NAMESPACE}::rmsnorm_eq_{sfx}"
    kern = compile_kernel(
        K.rmsnorm_eq_kernel,
        {"x_ptr": pt, "rms_w_ptr": "*fp32", "weq_ptr": pt, "HW": "i32", "eq_ptr": pt},
        {"EPS": EPS, "OUT_BF16": out_bf16, "BM": bm},
        sm,
    )

    @trtp.register(op)
    @resolved
    def _shape(x: trtp.TensorDesc, rms_w: trtp.TensorDesc, weq: trtp.TensorDesc) -> trtp.TensorDesc:
        hw = x.shape_expr[1] * x.shape_expr[2]
        return trtp.from_shape_expr((1, 4, hw, 32), x.dtype)

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        x: trtp.TensorDesc, rms_w: trtp.TensorDesc, weq: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc], tactic: int,
    ) -> Launch:
        hw = x.shape_expr[1] * x.shape_expr[2]
        return kernel_launch(kern, (trtp.cdiv(hw, bm), 1, 1), [hw])


@cache
def _reg_rmsnorm_pool_rkv(pt: str, out_bf16: int, sfx: str, sm: int, pool: int) -> None:
    bm = 16
    op = f"{NAMESPACE}::rmsnorm_pool{pool}x{pool}_rkv_{sfx}"
    kern = compile_kernel(
        K.rmsnorm_pool_rkv_kernel,
        {
            "x_ptr": pt, "rms_w_ptr": "*fp32", "wrk_ptr": pt, "wrv_ptr": pt,
            "H": "i32", "W": "i32", "PW": "i32", "PHW": "i32",
            "rk_ptr": pt, "rv_ptr": pt,
        },
        {"EPS": EPS, "OUT_BF16": out_bf16, "BM": bm, "POOL": pool},
        sm,
    )

    @trtp.register(op)
    @resolved
    def _shape(
        x: trtp.TensorDesc, rms_w: trtp.TensorDesc, wrk: trtp.TensorDesc, wrv: trtp.TensorDesc,
    ) -> tuple[trtp.TensorDesc, trtp.TensorDesc]:
        phw = (x.shape_expr[1] // pool) * (x.shape_expr[2] // pool)
        out = trtp.from_shape_expr((1, 4, phw, 32), x.dtype)
        return out, out.like()

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        x: trtp.TensorDesc, rms_w: trtp.TensorDesc, wrk: trtp.TensorDesc, wrv: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc, trtp.TensorDesc], tactic: int,
    ) -> Launch:
        h, w = x.shape_expr[1], x.shape_expr[2]
        pw = w // pool
        phw = (h // pool) * pw
        return kernel_launch(kern, (trtp.cdiv(phw, bm), 1, 1), [h, w, pw, phw])


@cache
def _reg_dict_dnorm_ekv(pt: str, out_bf16: int, sfx: str, sm: int, n_dict: int) -> None:
    op = f"{NAMESPACE}::dict_dnorm_ekv_n{n_dict}_{sfx}"
    kern = compile_kernel(
        K.dict_dnorm_ekv_kernel,
        {
            "d_raw_ptr": "*fp32", "read_out_ptr": pt, "dnorm_w_ptr": "*fp32",
            "wek_ptr": pt, "wev_ptr": pt,
            "ek_ptr": pt, "ev_ptr": pt,
        },
        {"EPS": EPS, "OUT_BF16": out_bf16, "N_DICT": n_dict},
        sm,
    )

    @trtp.register(op)
    @resolved
    def _shape(
        d_raw: trtp.TensorDesc, read_out: trtp.TensorDesc, dnorm_w: trtp.TensorDesc,
        wek: trtp.TensorDesc, wev: trtp.TensorDesc,
    ) -> tuple[trtp.TensorDesc, trtp.TensorDesc]:
        out = trtp.from_shape_expr((1, 4, n_dict, 32), read_out.dtype)
        return out, out.like()

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        d_raw: trtp.TensorDesc, read_out: trtp.TensorDesc, dnorm_w: trtp.TensorDesc,
        wek: trtp.TensorDesc, wev: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc, trtp.TensorDesc], tactic: int,
    ) -> Launch:
        return kernel_launch(kern, (n_dict // 64, 1, 1), [])


def _reg_silu(pt: str, out_bf16: int, sfx: str, sm: int) -> None:
    block = 256
    op = f"{NAMESPACE}::silu_{sfx}"
    kern = compile_kernel(
        K.silu_kernel,
        {"x_ptr": pt, "N": "i32", "out_ptr": pt},
        {"OUT_BF16": out_bf16, "BLOCK": block},
        sm,
        OPTIONS_1STAGE,
    )

    @trtp.register(op)
    @resolved
    def _shape(x: trtp.TensorDesc) -> trtp.TensorDesc:
        return x.like()

    @trtp.aot_impl(op)
    @resolved
    def _launch(x: trtp.TensorDesc, outputs: tuple[trtp.TensorDesc], tactic: int) -> Launch:
        n = x.shape_expr[0] * x.shape_expr[1] * x.shape_expr[2] * x.shape_expr[3]
        return kernel_launch(kern, (trtp.cdiv(n, block), 1, 1), [n])


def _reg_ps2_silu(pt: str, out_bf16: int, sfx: str, sm: int) -> None:
    bw = 128
    op = f"{NAMESPACE}::ps2_silu_{sfx}"
    kern = compile_kernel(
        K.pixel_shuffle2_silu_kernel,
        {"x_ptr": pt, "H": "i32", "W": "i32", "out_ptr": pt},
        {"OUT_BF16": out_bf16, "BW": bw},
        sm,
        OPTIONS_1STAGE,
    )

    @trtp.register(op)
    @resolved
    def _shape(x: trtp.TensorDesc) -> trtp.TensorDesc:
        c_out = x.shape_expr[1] // 4
        h2 = x.shape_expr[2] * 2
        w2 = x.shape_expr[3] * 2
        return trtp.from_shape_expr((x.shape_expr[0], c_out, h2, w2), x.dtype)

    @trtp.aot_impl(op)
    @resolved
    def _launch(x: trtp.TensorDesc, outputs: tuple[trtp.TensorDesc], tactic: int) -> Launch:
        c_out = x.shape_expr[1] // 4
        h, w = x.shape_expr[2], x.shape_expr[3]
        return kernel_launch(kern, (trtp.cdiv(w, bw), h, c_out), [h, w])


def _reg_ps2_silu_cat(pt: str, out_bf16: int, sfx: str, sm: int) -> None:
    bw = 128
    op = f"{NAMESPACE}::ps2_silu_cat_{sfx}"
    kern = compile_kernel(
        K.pixel_shuffle2_silu_cat_kernel,
        {"x_ptr": pt, "skip_ptr": pt, "H": "i32", "W": "i32", "C_MID": "i32", "out_ptr": pt},
        {"OUT_BF16": out_bf16, "BW": bw},
        sm,
        OPTIONS_1STAGE,
    )

    @trtp.register(op)
    @resolved
    def _shape(x: trtp.TensorDesc, skip: trtp.TensorDesc) -> trtp.TensorDesc:
        c_mid = x.shape_expr[1] // 4
        c_skip = skip.shape_expr[1]
        h2 = x.shape_expr[2] * 2
        w2 = x.shape_expr[3] * 2
        return trtp.from_shape_expr((x.shape_expr[0], c_mid + c_skip, h2, w2), x.dtype)

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        x: trtp.TensorDesc, skip: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc], tactic: int,
    ) -> Launch:
        c_mid = x.shape_expr[1] // 4
        c_skip = skip.shape_expr[1]
        h, w = x.shape_expr[2], x.shape_expr[3]
        return kernel_launch(kern, (trtp.cdiv(w, bw), h, c_mid + c_skip), [h, w, c_mid])


def _reg_ps2_crop_add_fp32(pt: str, sfx: str, sm: int) -> None:
    bw = 128
    op = f"{NAMESPACE}::ps2_crop_add_fp32_{sfx}"
    kern = compile_kernel(
        K.pixel_shuffle2_crop_add_fp32_kernel,
        {
            "x_ptr": pt, "base_ptr": "*fp32",
            "H2": "i32", "W2": "i32", "OH": "i32", "OW": "i32",
            "out_ptr": "*fp32",
        },
        {"BW": bw},
        sm,
        OPTIONS_1STAGE,
    )

    @trtp.register(op)
    @resolved
    def _shape(x: trtp.TensorDesc, base: trtp.TensorDesc) -> trtp.TensorDesc:
        return base.like()

    @trtp.aot_impl(op)
    @resolved
    def _launch(
        x: trtp.TensorDesc, base: trtp.TensorDesc,
        outputs: tuple[trtp.TensorDesc], tactic: int,
    ) -> Launch:
        h2, w2 = x.shape_expr[2], x.shape_expr[3]
        c_out = base.shape_expr[1]
        oh, ow = base.shape_expr[2], base.shape_expr[3]
        return kernel_launch(kern, (trtp.cdiv(ow // 2, bw), oh // 2, c_out), [h2, w2, oh, ow])
