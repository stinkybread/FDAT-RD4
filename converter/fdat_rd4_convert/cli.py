"""CLI for fdat-rd4-convert: turns an FDAT-RD4 checkpoint into a standalone TensorRT 11.x engine
with AOT-compiled Triton kernels embedded directly inside the .engine file."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from .checkpoint import PreparedWeights, detect_config, load_state_dict
from .engine import build_engine


def _parse_wh(text: str) -> tuple[int, int]:
    """Parse WIDTHxHEIGHT -> (H, W) tuple."""
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WIDTHxHEIGHT (e.g. 720x540), got {text!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"Dimensions must be positive, got {text!r}")
    return h, w


def _build_reference_model(cfg: dict, sd: dict[str, torch.Tensor]):
    """Load standalone FDATRD4 PyTorch reference for self-check."""
    ref_dir = Path(__file__).resolve().parent / "_ref"  # bundled standalone FDAT-RD4 reference (PyTorch only)
    if ref_dir.exists() and str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    import fdat_rd4 as ref_mod

    return ref_mod.fdat_rd4_from_state_dict(sd).eval()


def _run_self_check(
    engine_path: Path, cfg: dict, sd: dict[str, torch.Tensor], check_hw: tuple[int, int], gpu: int, verbose: bool
) -> None:
    h, w = check_hw
    rng = np.random.default_rng(42)
    # Realistic [0, 1] image distribution
    x_np = rng.uniform(0.0, 1.0, size=(1, 3, h, w)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.npy"
        out_p = Path(td) / "out.npy"
        np.save(in_p, x_np)
        cmd = [
            sys.executable, "-m", "fdat_rd4_convert.runner",
            "check", str(engine_path), str(gpu), "1" if verbose else "0", str(in_p), str(out_p),
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError("Isolated engine self-check subprocess failed!")
        y_trt = np.load(out_p)

    if np.isnan(y_trt).any() or np.isinf(y_trt).any():
        raise RuntimeError("Self-check FAILED: engine produced NaN/Inf!")

    model = _build_reference_model(cfg, sd)
    with torch.no_grad():
        y_pt = model(torch.from_numpy(x_np)).numpy()

    diff = np.abs(y_pt - y_trt)
    max_d = float(diff.max())
    mean_d = float(diff.mean())
    mse = float(np.mean((y_pt - y_trt) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    rel_l2 = float(np.linalg.norm(y_pt - y_trt) / max(np.linalg.norm(y_pt), 1e-12))
    print(
        f"Self-check PASSED (isolated process, no plugins registered) at {w}x{h}: "
        f"PSNR={psnr:.2f} dB | max_diff={max_d:.5f} | mean_diff={mean_d:.6f} | rel_L2={rel_l2:.5f}"
    )
    if rel_l2 > 0.02:
        raise RuntimeError(f"Self-check FAILED: rel_L2 {rel_l2:.5f} exceeds 0.02 threshold!")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fdat-rd4-convert",
        description="Convert an FDAT-RD4 checkpoint (.safetensors/.pth) into a standalone TensorRT 11.x "
                    "engine with embedded AOT-compiled Triton kernels (zero plugin DLLs at runtime).",
    )
    ap.add_argument("model", type=Path, help="Path to FDAT-RD4 .safetensors or .pth checkpoint")
    ap.add_argument("--size", type=_parse_wh, help="Fixed input size WIDTHxHEIGHT (e.g. 720x540)")
    ap.add_argument("--min", dest="min_hw", type=_parse_wh, help="Dynamic min WIDTHxHEIGHT (multiple of 60)")
    ap.add_argument("--opt", dest="opt_hw", type=_parse_wh, help="Dynamic opt WIDTHxHEIGHT (multiple of 60)")
    ap.add_argument("--max", dest="max_hw", type=_parse_wh, help="Dynamic max WIDTHxHEIGHT (multiple of 60)")
    ap.add_argument("--precision", choices=("bf16", "fp16"), default="fp16", help="Compute precision (default: fp16)")
    ap.add_argument("--state-key", default=None, help="State dict key inside .pth checkpoint")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index (default: 0)")
    ap.add_argument("--out", type=Path, default=None, help="Output .engine path")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output engine")
    ap.add_argument("--no-check", action="store_true", help="Skip PyTorch self-check")
    ap.add_argument("--benchmark", action="store_true", help="Run isolated GPU benchmark after build")
    ap.add_argument("--profile", action="store_true", help="Print per-layer TRT timing breakdown (implies --benchmark)")
    ap.add_argument("--test", type=Path, default=None, help="Upscale a test image PNG/JPG with the built engine")
    ap.add_argument("--verbose", action="store_true", help="Verbose TensorRT logging")
    args = ap.parse_args(argv)

    if args.profile:
        args.benchmark = True

    fixed_hw = args.size
    profile_hw = None
    if fixed_hw is None:
        if not (args.min_hw and args.opt_hw and args.max_hw):
            ap.error("Specify either --size WIDTHxHEIGHT or all of --min, --opt, --max")
        for lbl, (h, w) in [("min", args.min_hw), ("opt", args.opt_hw), ("max", args.max_hw)]:
            if h % 60 != 0 or w % 60 != 0:
                ap.error(f"Dynamic --{lbl} ({w}x{h}) must be multiples of 60 in both dimensions")
        profile_hw = (args.min_hw, args.opt_hw, args.max_hw)
        tag = f"dyn_{args.min_hw[1]}x{args.min_hw[0]}_{args.max_hw[1]}x{args.max_hw[0]}"
        bench_hw = args.opt_hw
    else:
        tag = f"{fixed_hw[1]}x{fixed_hw[0]}"
        bench_hw = fixed_hw

    sd = load_state_dict(args.model, state_key=args.state_key)
    cfg = detect_config(sd)
    pw = PreparedWeights(cfg=cfg, sd=sd, precision=args.precision)

    out_path = args.out or args.model.with_name(
        f"{args.model.stem}_{tag}_{args.precision}_trt{trt.__version__}.engine"
    )
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --overwrite to replace it.")

    print(
        f"Building FDAT-RD4 ({cfg['stem']} stem) -> {out_path.name} "
        f"[precision={args.precision}, TRT {trt.__version__}, {tag}]...",
        flush=True,
    )
    t0 = time.perf_counter()
    plan = build_engine(pw, gpu=args.gpu, fixed_hw=fixed_hw, profile_hw=profile_hw, verbose=args.verbose)
    build_s = time.perf_counter() - t0
    out_path.write_bytes(plan)
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "arch": "FDAT-RD4",
                "trt_version": trt.__version__,
                "precision": args.precision,
                "config": cfg,
                "fixed_hw": list(fixed_hw) if fixed_hw else None,
                "profile_hw": [list(x) for x in profile_hw] if profile_hw else None,
            },
            indent=2,
        )
    )
    print(f"Built {out_path.name} ({len(plan)/1024/1024:.2f} MiB) in {build_s:.1f}s.", flush=True)

    if not args.no_check:
        # Keep CPU check fast: for huge sizes (>540p) check at min_hw or 120x120 if dynamic, else fixed_hw
        check_hw = fixed_hw if fixed_hw is not None else args.min_hw
        _run_self_check(out_path, cfg, sd, check_hw, args.gpu, args.verbose)

    if args.benchmark:
        cmd = [
            sys.executable, "-m", "fdat_rd4_convert.runner",
            "bench", str(out_path), str(args.gpu), "1" if args.verbose else "0",
            str(bench_hw[0]), str(bench_hw[1]), "1" if args.profile else "0",
        ]
        subprocess.run(cmd, check=True)

    if args.test is not None:
        out_png = args.test.with_name(f"{args.test.stem}_{out_path.stem}.png")
        cmd = [
            sys.executable, "-m", "fdat_rd4_convert.runner",
            "test", str(out_path), str(args.gpu), "1" if args.verbose else "0",
            str(args.test), str(out_png),
        ]
        subprocess.run(cmd, check=True)

    return 0
