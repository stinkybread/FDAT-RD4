"""Optimized zero-spill mega-fused Triton AOT kernels for FDAT-RD4 (C=128, nh=4, hd=32, ffn_hd=192, dict=64, pool=5).

Performance design:
  - BM=32 (16 for pool5x5) with num_warps=4 keeps register usage low (0 local-memory spilling)
  - Full-width Tensor Core MMAs (N=64 and N=128 instead of N=16/N=32)
  - Planar (3, H, W, 64) layout for FFN (u, sv) gives 100% contiguous power-of-2 128-byte coalesced
    accesses and 3x less L2 cache waste in 3x3 DWConv
  - 1D row-strip tiling (TH=1, TW=32) in DWConv3x3 makes all 3 neighbor rows contiguous streams
    with scalar Y bounds checking
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def window_qkv_rope_kernel(
    x_ptr,
    rms_w_ptr,
    wq1_ptr,  # (128, 64) = [h0_re(16), h1_re(16), h2_re(16), h3_re(16)], pre-scaled by 32^-0.5
    wq2_ptr,  # (128, 64) = [h0_im(16), h1_im(16), h2_im(16), h3_im(16)], pre-scaled by 32^-0.5
    wk1_ptr,  # (128, 64)
    wk2_ptr,  # (128, 64)
    wv_ptr,   # (128, 128) = [h0(32), h1(32), h2(32), h3(32)]
    cos_ptr,  # (N_TOK, 16) FP32
    sin_ptr,  # (N_TOK, 16) FP32
    H: tl.int32,
    W: tl.int32,
    nw_x: tl.int32,
    q_ptr,
    k_ptr,
    v_ptr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    N_TOK: tl.constexpr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """Fused FP32 RMSNorm + (shifted/unshifted) window gather + 5 full-width QKV MMAs + 2D RoPE."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid_w = tl.program_id(0)
    pid_m = tl.program_id(1)

    wy = pid_w // nw_x
    wx = pid_w % nw_x
    tok = pid_m * BM + tl.arange(0, BM)
    t_mask = tok < N_TOK
    ly = tok // WW
    lx = tok % WW
    gy = wy * WH + ly - SH
    gx = wx * WW + lx - SW
    in_bounds = t_mask & (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)

    c128 = tl.arange(0, 128)
    x = tl.load(
        x_ptr + (gy * W + gx)[:, None] * 128 + c128[None, :],
        mask=in_bounds[:, None],
        other=0.0,
    ).to(tl.float32)

    rms = tl.math.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 128.0) + EPS)
    rw = tl.load(rms_w_ptr + c128)
    xn = (x * rms[:, None] * rw[None, :]).to(dtype)

    # Broadcast (BM, 16) cos/sin across all 4 heads -> (BM, 64)
    c64 = tl.arange(0, 64)
    h_of_64 = c64 // 16
    f_of_64 = c64 % 16
    cos = tl.load(cos_ptr + tok[:, None] * 16 + f_of_64[None, :], mask=t_mask[:, None], other=0.0)
    sin = tl.load(sin_ptr + tok[:, None] * 16 + f_of_64[None, :], mask=t_mask[:, None], other=0.0)

    # Output offset for 64-wide half-heads: ((pid_w * 4 + h) * N_TOK + tok) * 32 + f
    out64_base = ((pid_w * 4 + h_of_64[None, :]) * N_TOK + tok[:, None]) * 32 + f_of_64[None, :]

    # Q (2x N=64 MMAs, sequential weight loads so wq1/wq2 share 16 KiB smem)
    q1 = tl.dot(xn, tl.load(wq1_ptr + c128[:, None] * 64 + c64[None, :]))
    q2 = tl.dot(xn, tl.load(wq2_ptr + c128[:, None] * 64 + c64[None, :]))
    tl.store(q_ptr + out64_base, (q1 * cos - q2 * sin).to(dtype), mask=t_mask[:, None])
    tl.store(q_ptr + out64_base + 16, (q2 * cos + q1 * sin).to(dtype), mask=t_mask[:, None])

    # K (2x N=64 MMAs, sequential weight loads)
    k1 = tl.dot(xn, tl.load(wk1_ptr + c128[:, None] * 64 + c64[None, :]))
    k2 = tl.dot(xn, tl.load(wk2_ptr + c128[:, None] * 64 + c64[None, :]))
    tl.store(k_ptr + out64_base, (k1 * cos - k2 * sin).to(dtype), mask=t_mask[:, None])
    tl.store(k_ptr + out64_base + 16, (k2 * cos + k1 * sin).to(dtype), mask=t_mask[:, None])

    # V (2x N=64 MMAs so wv shares the same 16 KiB smem buffer -> 2x SM occupancy)
    hv_of = c64 // 32
    fv_of = c64 % 32
    v01 = tl.dot(xn, tl.load(wv_ptr + c128[:, None] * 128 + c64[None, :])).to(dtype)
    tl.store(
        v_ptr + ((pid_w * 4 + hv_of[None, :]) * N_TOK + tok[:, None]) * 32 + fv_of[None, :],
        v01,
        mask=t_mask[:, None],
    )
    v23 = tl.dot(xn, tl.load(wv_ptr + c128[:, None] * 128 + (64 + c64)[None, :])).to(dtype)
    tl.store(
        v_ptr + ((pid_w * 4 + (2 + hv_of)[None, :]) * N_TOK + tok[:, None]) * 32 + fv_of[None, :],
        v23,
        mask=t_mask[:, None],
    )


@triton.jit
def unwindow_proj_res_norm_fc1_kernel(
    attn_ptr,
    res_ptr,
    wp_ptr,     # (4, 32, 128)
    bp_ptr,     # (128,) FP32
    rms2_w_ptr, # (128,) FP32
    wfc1_u_ptr, # (3, 128, 64) planar
    wfc1_v_ptr, # (3, 128, 64) planar
    H: tl.int32,
    W: tl.int32,
    nw_x: tl.int32,
    new_res_ptr, # (1, H, W, 128)
    u_ptr,       # (3, H, W, 64) planar!
    sv_ptr,      # (3, H, W, 64) planar!
    WH: tl.constexpr,
    WW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    N_TOK: tl.constexpr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BM: tl.constexpr,
    PLANES: tl.constexpr,
):
    """Fused unwindow + shift-crop + proj(folded ls1) + res add + FP32 RMSNorm n2 + FFN fc1 (planar PLANESx64)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid = tl.program_id(0)
    hw = H * W
    p = pid * BM + tl.arange(0, BM)
    pm = p < hw

    gy = p // W
    gx = p % W
    sy = gy + SH
    sx = gx + SW
    w_idx = (sy // WH) * nw_x + (sx // WW)
    tok = (sy % WH) * WW + (sx % WW)

    c128 = tl.arange(0, 128)
    h32 = tl.arange(0, 32)
    acc = tl.zeros((BM, 128), dtype=tl.float32)

    for h in tl.static_range(4):
        a_h = tl.load(
            attn_ptr + ((w_idx * 4 + h) * N_TOK + tok)[:, None] * 32 + h32[None, :],
            mask=pm[:, None],
            other=0.0,
        )
        wp_h = tl.load(wp_ptr + h * 4096 + h32[:, None] * 128 + c128[None, :])
        acc += tl.dot(a_h, wp_h)

    bp = tl.load(bp_ptr + c128)
    res = tl.load(res_ptr + p[:, None] * 128 + c128[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
    nr = (acc + bp[None, :] + res).to(dtype)
    tl.store(new_res_ptr + p[:, None] * 128 + c128[None, :], nr, mask=pm[:, None])

    nrf = nr.to(tl.float32)
    rms = tl.math.rsqrt(tl.sum(nrf * nrf, axis=1) * (1.0 / 128.0) + EPS)
    rw2 = tl.load(rms2_w_ptr + c128)
    xn2 = (nrf * rms[:, None] * rw2[None, :]).to(dtype)

    c64 = tl.arange(0, 64)
    plane_stride = hw * 64
    for ci in tl.static_range(PLANES):
        dst = ci * plane_stride + p[:, None] * 64 + c64[None, :]
        wu = tl.load(wfc1_u_ptr + ci * 8192 + c128[:, None] * 64 + c64[None, :])
        u_c = tl.dot(xn2, wu).to(dtype)
        tl.store(u_ptr + dst, u_c, mask=pm[:, None])
        wv = tl.load(wfc1_v_ptr + ci * 8192 + c128[:, None] * 64 + c64[None, :])
        v_f = tl.dot(xn2, wv)
        sv_c = (v_f * tl.sigmoid(v_f)).to(dtype)
        tl.store(sv_ptr + dst, sv_c, mask=pm[:, None])


@triton.jit
def flat_proj_res_norm_fc1_kernel(
    attn_ptr,
    res_ptr,
    wp_ptr,
    bp_ptr,
    rms2_w_ptr,
    wfc1_u_ptr,
    wfc1_v_ptr,
    HW: tl.int32,
    new_res_ptr,
    u_ptr,
    sv_ptr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BM: tl.constexpr,
    PLANES: tl.constexpr,
):
    """Fused head-merge from (1, 4, HW, 32) + proj + res add + FP32 RMSNorm n2 + FFN fc1 (planar PLANESx64)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid = tl.program_id(0)
    p = pid * BM + tl.arange(0, BM)
    pm = p < HW

    c128 = tl.arange(0, 128)
    h32 = tl.arange(0, 32)
    acc = tl.zeros((BM, 128), dtype=tl.float32)

    for h in tl.static_range(4):
        a_h = tl.load(
            attn_ptr + (h * HW + p)[:, None] * 32 + h32[None, :],
            mask=pm[:, None],
            other=0.0,
        )
        wp_h = tl.load(wp_ptr + h * 4096 + h32[:, None] * 128 + c128[None, :])
        acc += tl.dot(a_h, wp_h)

    bp = tl.load(bp_ptr + c128)
    res = tl.load(res_ptr + p[:, None] * 128 + c128[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
    nr = (acc + bp[None, :] + res).to(dtype)
    tl.store(new_res_ptr + p[:, None] * 128 + c128[None, :], nr, mask=pm[:, None])

    nrf = nr.to(tl.float32)
    rms = tl.math.rsqrt(tl.sum(nrf * nrf, axis=1) * (1.0 / 128.0) + EPS)
    rw2 = tl.load(rms2_w_ptr + c128)
    xn2 = (nrf * rms[:, None] * rw2[None, :]).to(dtype)

    c64 = tl.arange(0, 64)
    plane_stride = HW * 64
    for ci in tl.static_range(PLANES):
        dst = ci * plane_stride + p[:, None] * 64 + c64[None, :]
        wu = tl.load(wfc1_u_ptr + ci * 8192 + c128[:, None] * 64 + c64[None, :])
        u_c = tl.dot(xn2, wu).to(dtype)
        tl.store(u_ptr + dst, u_c, mask=pm[:, None])
        wv = tl.load(wfc1_v_ptr + ci * 8192 + c128[:, None] * 64 + c64[None, :])
        v_f = tl.dot(xn2, wv)
        sv_c = (v_f * tl.sigmoid(v_f)).to(dtype)
        tl.store(sv_ptr + dst, sv_c, mask=pm[:, None])


@triton.jit
def dwconv3x3_swiglu_fc2_res_kernel(
    u_ptr,    # (3, H, W, 64) planar!
    sv_ptr,   # (3, H, W, 64) planar!
    res_ptr,  # (1, H, W, 128)
    dw_w_ptr, # (3, 9, 64) FP32
    wfc2_ptr, # (3, 64, 128)
    H: tl.int32,
    W: tl.int32,
    out_ptr,  # (1, H, W, 128)
    OUT_BF16: tl.constexpr,
    TW: tl.constexpr,
    PLANES: tl.constexpr,
):
    """1D row-strip tiled (1 x TW) planar 3x3 DWConv(u) * SiLU(v) + fc2(folded ls2) + res add.
    Scalar Y bounds + 100% contiguous 64-channel row streams + zero register spilling."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    tx = tl.program_id(0)
    py = tl.program_id(1)  # SCALAR row!
    px = tx * TW + tl.arange(0, TW)
    pm = px < W

    c64 = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    acc = tl.zeros((TW, 128), dtype=tl.float32)
    plane_stride = H * W * 64
    row_curr = py * W

    for ci in tl.static_range(PLANES):
        p_off = ci * plane_stride
        dw = tl.zeros((TW, 64), dtype=tl.float32)
        for ky in tl.static_range(3):
            ny = py + (ky - 1)
            if (ny >= 0) & (ny < H):
                rb = ny * W
                for kx in tl.static_range(3):
                    nx = px + (kx - 1)
                    nm = pm & (nx >= 0) & (nx < W)
                    tap_u = tl.load(
                        u_ptr + p_off + (rb + nx)[:, None] * 64 + c64[None, :],
                        mask=nm[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    tap_w = tl.load(dw_w_ptr + (ci * 9 + ky * 3 + kx) * 64 + c64)
                    dw += tap_u * tap_w[None, :]
        sv = tl.load(
            sv_ptr + p_off + (row_curr + px)[:, None] * 64 + c64[None, :],
            mask=pm[:, None],
            other=0.0,
        ).to(tl.float32)
        h_c = (dw * sv).to(dtype)
        w2 = tl.load(wfc2_ptr + ci * 8192 + c64[:, None] * 128 + c128[None, :])
        acc += tl.dot(h_c, w2)

    off = (row_curr + px)[:, None] * 128 + c128[None, :]
    res = tl.load(res_ptr + off, mask=pm[:, None], other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (acc + res).to(dtype), mask=pm[:, None])


@triton.jit
def dwconv3x3_swiglu_fc2_res_group_kernel(
    u_ptr,
    sv_ptr,
    res_ptr,
    gres_ptr,
    dw_w_ptr,
    wfc2_ptr,
    H: tl.int32,
    W: tl.int32,
    out_ptr,
    OUT_BF16: tl.constexpr,
    TW: tl.constexpr,
    PLANES: tl.constexpr,
):
    """Same as dwconv3x3_swiglu_fc2_res_kernel, plus group residual add (block 3 of each group)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    tx = tl.program_id(0)
    py = tl.program_id(1)
    px = tx * TW + tl.arange(0, TW)
    pm = px < W

    c64 = tl.arange(0, 64)
    c128 = tl.arange(0, 128)
    acc = tl.zeros((TW, 128), dtype=tl.float32)
    plane_stride = H * W * 64
    row_curr = py * W

    for ci in tl.static_range(PLANES):
        p_off = ci * plane_stride
        dw = tl.zeros((TW, 64), dtype=tl.float32)
        for ky in tl.static_range(3):
            ny = py + (ky - 1)
            if (ny >= 0) & (ny < H):
                rb = ny * W
                for kx in tl.static_range(3):
                    nx = px + (kx - 1)
                    nm = pm & (nx >= 0) & (nx < W)
                    tap_u = tl.load(
                        u_ptr + p_off + (rb + nx)[:, None] * 64 + c64[None, :],
                        mask=nm[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    tap_w = tl.load(dw_w_ptr + (ci * 9 + ky * 3 + kx) * 64 + c64)
                    dw += tap_u * tap_w[None, :]
        sv = tl.load(
            sv_ptr + p_off + (row_curr + px)[:, None] * 64 + c64[None, :],
            mask=pm[:, None],
            other=0.0,
        ).to(tl.float32)
        h_c = (dw * sv).to(dtype)
        w2 = tl.load(wfc2_ptr + ci * 8192 + c64[:, None] * 128 + c128[None, :])
        acc += tl.dot(h_c, w2)

    off = (row_curr + px)[:, None] * 128 + c128[None, :]
    res = tl.load(res_ptr + off, mask=pm[:, None], other=0.0).to(tl.float32)
    gres = tl.load(gres_ptr + off, mask=pm[:, None], other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (acc + res + gres).to(dtype), mask=pm[:, None])


@triton.jit
def rmsnorm_eq_kernel(
    x_ptr,
    rms_w_ptr,
    weq_ptr,  # (128, 128) = [h0(32), h1(32), h2(32), h3(32)], pre-scaled by 32^-0.5
    HW: tl.int32,
    eq_ptr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BM: tl.constexpr,
):
    """FP32 RMSNorm(x) -> single N=128 e_q MMA -> (1, 4, HW, 32)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid = tl.program_id(0)
    p = pid * BM + tl.arange(0, BM)
    pm = p < HW

    c128 = tl.arange(0, 128)
    x = tl.load(x_ptr + p[:, None] * 128 + c128[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
    rms = tl.math.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 128.0) + EPS)
    rw = tl.load(rms_w_ptr + c128)
    xn = (x * rms[:, None] * rw[None, :]).to(dtype)

    weq = tl.load(weq_ptr + c128[:, None] * 128 + c128[None, :])
    eq = tl.dot(xn, weq).to(dtype)
    h_of = c128 // 32
    f_of = c128 % 32
    tl.store(eq_ptr + (h_of[None, :] * HW + p[:, None]) * 32 + f_of[None, :], eq, mask=pm[:, None])


@triton.jit
def rmsnorm_pool_rkv_kernel(
    x_ptr,
    rms_w_ptr,
    wrk_ptr,  # (128, 128)
    wrv_ptr,  # (128, 128)
    H: tl.int32,
    W: tl.int32,
    PW: tl.int32,
    PHW: tl.int32,
    rk_ptr,
    rv_ptr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BM: tl.constexpr,
    POOL: tl.constexpr,
):
    """Zero-spill FP32 RMSNorm + POOLxPOOL block mean + 2x N=128 MMAs -> (1, 4, PHW, 32)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid = tl.program_id(0)
    cell = pid * BM + tl.arange(0, BM)
    cm = cell < PHW
    by = cell // PW
    bx = cell % PW

    c128 = tl.arange(0, 128)
    rw = tl.load(rms_w_ptr + c128)
    avg = tl.zeros((BM, 128), dtype=tl.float32)

    for dy in tl.static_range(POOL):
        gy = by * POOL + dy
        for dx in tl.static_range(POOL):
            gx = bx * POOL + dx
            x = tl.load(
                x_ptr + (gy * W + gx)[:, None] * 128 + c128[None, :],
                mask=cm[:, None],
                other=0.0,
            ).to(tl.float32)
            rms = tl.math.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 128.0) + EPS)
            xn = (x * rms[:, None] * rw[None, :]).to(dtype).to(tl.float32)
            avg += xn

    xp = (avg * (1.0 / (POOL * POOL))).to(dtype)
    h_of = c128 // 32
    f_of = c128 % 32
    dst = (h_of[None, :] * PHW + cell[:, None]) * 32 + f_of[None, :]
    wrk = tl.load(wrk_ptr + c128[:, None] * 128 + c128[None, :])
    rk = tl.dot(xp, wrk).to(dtype)
    tl.store(rk_ptr + dst, rk, mask=cm[:, None])
    wrv = tl.load(wrv_ptr + c128[:, None] * 128 + c128[None, :])
    rv = tl.dot(xp, wrv).to(dtype)
    tl.store(rv_ptr + dst, rv, mask=cm[:, None])


@triton.jit
def dict_dnorm_ekv_kernel(
    d_raw_ptr,
    read_out_ptr,
    dnorm_w_ptr,
    wek_ptr,
    wev_ptr,
    ek_ptr,
    ev_ptr,
    EPS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    N_DICT: tl.constexpr,
):
    """64-token tiled CTA: d = d_raw + concat_heads(read_out) -> FP32 RMSNorm -> e_k, e_v (1, 4, N_DICT, 32)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    bid = tl.program_id(0)
    tok = bid * 64 + tl.arange(0, 64)
    h32 = tl.arange(0, 32)

    sq = tl.zeros((64,), dtype=tl.float32)
    for h in tl.static_range(4):
        dr_h = tl.load(d_raw_ptr + tok[:, None] * 128 + (h * 32 + h32)[None, :])
        ro_h = tl.load(read_out_ptr + (h * N_DICT + tok)[:, None] * 32 + h32[None, :]).to(tl.float32)
        dh = (dr_h + ro_h).to(dtype).to(tl.float32)
        sq += tl.sum(dh * dh, axis=1)

    rms = tl.math.rsqrt(sq * (1.0 / 128.0) + EPS)

    for oh in tl.static_range(4):
        ek_acc = tl.zeros((64, 32), dtype=tl.float32)
        ev_acc = tl.zeros((64, 32), dtype=tl.float32)
        for ih in tl.static_range(4):
            dr_h = tl.load(d_raw_ptr + tok[:, None] * 128 + (ih * 32 + h32)[None, :])
            ro_h = tl.load(read_out_ptr + (ih * N_DICT + tok)[:, None] * 32 + h32[None, :]).to(tl.float32)
            dh = (dr_h + ro_h).to(dtype).to(tl.float32)
            dw_h = tl.load(dnorm_w_ptr + ih * 32 + h32)
            dn_h = (dh * rms[:, None] * dw_h[None, :]).to(dtype)
            wek_blk = tl.load(wek_ptr + oh * 4096 + (ih * 32 + h32)[:, None] * 32 + h32[None, :])
            wev_blk = tl.load(wev_ptr + oh * 4096 + (ih * 32 + h32)[:, None] * 32 + h32[None, :])
            ek_acc += tl.dot(dn_h, wek_blk)
            ev_acc += tl.dot(dn_h, wev_blk)
        tl.store(ek_ptr + (oh * N_DICT + tok)[:, None] * 32 + h32[None, :], ek_acc.to(dtype))
        tl.store(ev_ptr + (oh * N_DICT + tok)[:, None] * 32 + h32[None, :], ev_acc.to(dtype))


@triton.jit
def pixel_shuffle2_silu_kernel(
    x_ptr,       # (1, C_OUT * 4, H, W) low-prec
    H: tl.int32,
    W: tl.int32,
    out_ptr,     # (1, C_OUT, 2*H, 2*W) low-prec
    OUT_BF16: tl.constexpr,
    BW: tl.constexpr,
):
    """Fused PixelShuffle(2) + SiLU in one coalesced pass (eliminates TRT FP16 Myelin bloat + Reformat)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    tx = tl.program_id(0)
    y = tl.program_id(1)
    c = tl.program_id(2)

    x = tx * BW + tl.arange(0, BW)
    xm = x < W
    hw = H * W
    base = (c * 4) * hw + y * W + x

    v00 = tl.load(x_ptr + base, mask=xm, other=0.0).to(tl.float32)
    v01 = tl.load(x_ptr + base + hw, mask=xm, other=0.0).to(tl.float32)
    v10 = tl.load(x_ptr + base + 2 * hw, mask=xm, other=0.0).to(tl.float32)
    v11 = tl.load(x_ptr + base + 3 * hw, mask=xm, other=0.0).to(tl.float32)

    s00 = (v00 * tl.sigmoid(v00)).to(dtype)
    s01 = (v01 * tl.sigmoid(v01)).to(dtype)
    s10 = (v10 * tl.sigmoid(v10)).to(dtype)
    s11 = (v11 * tl.sigmoid(v11)).to(dtype)

    r0 = tl.interleave(s00, s01)
    r1 = tl.interleave(s10, s11)

    w2 = 2 * W
    ox = tx * (2 * BW) + tl.arange(0, 2 * BW)
    om = ox < w2
    obase = c * (2 * H) * w2 + (2 * y) * w2 + ox
    tl.store(out_ptr + obase, r0, mask=om)
    tl.store(out_ptr + obase + w2, r1, mask=om)


@triton.jit
def pixel_shuffle2_crop_add_fp32_kernel(
    x_ptr,       # (1, C_OUT * 4, H2, W2) low-prec
    base_ptr,    # (1, C_OUT, OH, OW) FP32
    H2: tl.int32,
    W2: tl.int32,
    OH: tl.int32,
    OW: tl.int32,
    out_ptr,     # (1, C_OUT, OH, OW) FP32
    BW: tl.constexpr,
):
    """Fused PixelShuffle(2) + crop(OH, OW) + FP32 cast + add(base_2x) in one coalesced pass."""
    tx = tl.program_id(0)
    y = tl.program_id(1)
    c = tl.program_id(2)

    ow_h = OW // 2
    x = tx * BW + tl.arange(0, BW)
    xm = x < ow_h
    hw2 = H2 * W2
    base_u2 = (c * 4) * hw2 + y * W2 + x

    v00 = tl.load(x_ptr + base_u2, mask=xm, other=0.0).to(tl.float32)
    v01 = tl.load(x_ptr + base_u2 + hw2, mask=xm, other=0.0).to(tl.float32)
    v10 = tl.load(x_ptr + base_u2 + 2 * hw2, mask=xm, other=0.0).to(tl.float32)
    v11 = tl.load(x_ptr + base_u2 + 3 * hw2, mask=xm, other=0.0).to(tl.float32)

    r0 = tl.interleave(v00, v01)
    r1 = tl.interleave(v10, v11)

    ox = tx * (2 * BW) + tl.arange(0, 2 * BW)
    om = ox < OW
    obase = c * OH * OW + (2 * y) * OW + ox
    b0 = tl.load(base_ptr + obase, mask=om, other=0.0)
    b1 = tl.load(base_ptr + obase + OW, mask=om, other=0.0)
    tl.store(out_ptr + obase, b0 + r0, mask=om)
    tl.store(out_ptr + obase + OW, b1 + r1, mask=om)


@triton.jit
def silu_kernel(
    x_ptr,
    N: tl.int32,
    out_ptr,
    OUT_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Coalesced FP32-accumulated SiLU (avoids TRT 11.2 FP16 Myelin elementwise bloat)."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    v = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (v * tl.sigmoid(v)).to(dtype), mask=m)


@triton.jit
def pixel_shuffle2_silu_cat_kernel(
    x_ptr,       # (1, C_MID * 4, H, W) low-prec
    skip_ptr,    # (1, C_SKIP, 2*H, 2*W) low-prec
    H: tl.int32,
    W: tl.int32,
    C_MID: tl.int32,
    out_ptr,     # (1, C_MID + C_SKIP, 2*H, 2*W) low-prec
    OUT_BF16: tl.constexpr,
    BW: tl.constexpr,
):
    """Fused PixelShuffle(2) + SiLU + channel concat with LR skip in one coalesced pass."""
    dtype = tl.bfloat16 if OUT_BF16 else tl.float16
    tx = tl.program_id(0)
    y = tl.program_id(1)
    c = tl.program_id(2)

    w2 = 2 * W
    h2 = 2 * H
    ox = tx * (2 * BW) + tl.arange(0, 2 * BW)
    om = ox < w2
    obase = c * h2 * w2 + (2 * y) * w2 + ox

    if c < C_MID:
        x = tx * BW + tl.arange(0, BW)
        xm = x < W
        hw = H * W
        base = (c * 4) * hw + y * W + x
        v00 = tl.load(x_ptr + base, mask=xm, other=0.0).to(tl.float32)
        v01 = tl.load(x_ptr + base + hw, mask=xm, other=0.0).to(tl.float32)
        v10 = tl.load(x_ptr + base + 2 * hw, mask=xm, other=0.0).to(tl.float32)
        v11 = tl.load(x_ptr + base + 3 * hw, mask=xm, other=0.0).to(tl.float32)
        s00 = (v00 * tl.sigmoid(v00)).to(dtype)
        s01 = (v01 * tl.sigmoid(v01)).to(dtype)
        s10 = (v10 * tl.sigmoid(v10)).to(dtype)
        s11 = (v11 * tl.sigmoid(v11)).to(dtype)
        r0 = tl.interleave(s00, s01)
        r1 = tl.interleave(s10, s11)
        tl.store(out_ptr + obase, r0, mask=om)
        tl.store(out_ptr + obase + w2, r1, mask=om)
    else:
        sc = c - C_MID
        sbase = sc * h2 * w2 + (2 * y) * w2 + ox
        r0 = tl.load(skip_ptr + sbase, mask=om, other=0.0)
        r1 = tl.load(skip_ptr + sbase + w2, mask=om, other=0.0)
        tl.store(out_ptr + obase, r0, mask=om)
        tl.store(out_ptr + obase + w2, r1, mask=om)
