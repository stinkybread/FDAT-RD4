"""Standalone TensorRT engine runner (loads .engine with NO plugins imported!).

Proves the built engine embeds all Triton AOT PTX kernels and loads cleanly in any
TensorRT 11.x host (VapourKit / vsmlrt / chaiNNer / C++).

Usage:
    python -m fdat_rd4_convert.runner check ENGINE GPU VERBOSE INPUT.npy OUTPUT.npy
    python -m fdat_rd4_convert.runner bench ENGINE GPU VERBOSE HEIGHT WIDTH [PROFILE]
    python -m fdat_rd4_convert.runner test  ENGINE GPU VERBOSE IMAGE.png OUTPUT.png
"""
from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart


def _ok(res: tuple[Any, ...]) -> Any:
    if res[0] != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error {res[0]}")
    return res[1] if len(res) == 2 else None


def _logger(verbose: bool) -> trt.ILogger:
    shown = trt.ILogger.Severity.INFO if verbose else trt.ILogger.Severity.ERROR

    class _L(trt.ILogger):
        def __init__(self) -> None:
            trt.ILogger.__init__(self)

        def log(self, severity: trt.ILogger.Severity, message: str) -> None:
            if severity <= shown:
                print(f"TensorRT {severity.name.lower()}: {message}", flush=True)

    return _L()


class Session:
    def __init__(self, engine_path: Path, gpu: int = 0, verbose: bool = False) -> None:
        _ok(cudart.cudaSetDevice(gpu))
        self.runtime = trt.Runtime(_logger(verbose))
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise SystemExit(
                f"Failed to load {engine_path.name} in TensorRT {trt.__version__} (must match build GPU & TRT version)."
            )
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.in_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out_name = next(n for n in names if n != self.in_name)
        self.stream = _ok(cudart.cudaStreamCreate())
        self.x_dev: int | None = None
        self.y_dev: int | None = None

    def _free(self) -> None:
        if self.x_dev is not None:
            cudart.cudaFree(self.x_dev)
            self.x_dev = None
        if self.y_dev is not None:
            cudart.cudaFree(self.y_dev)
            self.y_dev = None

    def run(self, x: np.ndarray) -> np.ndarray:
        self._free()
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.context.set_input_shape(self.in_name, x.shape)
        out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        y = np.empty(out_shape, dtype=np.float32)
        self.x_dev = _ok(cudart.cudaMalloc(x.nbytes))
        self.y_dev = _ok(cudart.cudaMalloc(y.nbytes))
        _ok(cudart.cudaMemcpy(self.x_dev, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
        self.context.set_tensor_address(self.in_name, int(self.x_dev))
        self.context.set_tensor_address(self.out_name, int(self.y_dev))
        if not self.context.execute_async_v3(int(self.stream)):
            raise RuntimeError("TensorRT execute_async_v3 failed.")
        _ok(cudart.cudaStreamSynchronize(self.stream))
        _ok(cudart.cudaMemcpy(y.ctypes.data, self.y_dev, y.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        return y

    def bench_ms(self, warmup: int = 20, iters: int = 60) -> tuple[float, float]:
        """Return (raw_stream_median_ms, cuda_graph_median_ms) for the last run() shape."""
        # 1. Raw execute_async_v3
        for _ in range(warmup):
            self.context.execute_async_v3(int(self.stream))
        _ok(cudart.cudaStreamSynchronize(self.stream))
        start, end = _ok(cudart.cudaEventCreate()), _ok(cudart.cudaEventCreate())
        raw_times = []
        for _ in range(iters):
            _ok(cudart.cudaEventRecord(start, self.stream))
            self.context.execute_async_v3(int(self.stream))
            _ok(cudart.cudaEventRecord(end, self.stream))
            _ok(cudart.cudaEventSynchronize(end))
            raw_times.append(_ok(cudart.cudaEventElapsedTime(start, end)))

        # 2. CUDA graph replay (matches dual-convert runner.py)
        mode = cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
        _ok(cudart.cudaStreamBeginCapture(self.stream, mode))
        launched = self.context.execute_async_v3(int(self.stream))
        graph = _ok(cudart.cudaStreamEndCapture(self.stream))
        if not launched:
            raise RuntimeError("CUDA graph capture failed.")
        replay = _ok(cudart.cudaGraphInstantiate(graph, 0))
        for _ in range(warmup):
            _ok(cudart.cudaGraphLaunch(replay, self.stream))
        _ok(cudart.cudaStreamSynchronize(self.stream))
        graph_times = []
        for _ in range(iters):
            _ok(cudart.cudaEventRecord(start, self.stream))
            _ok(cudart.cudaGraphLaunch(replay, self.stream))
            _ok(cudart.cudaEventRecord(end, self.stream))
            _ok(cudart.cudaEventSynchronize(end))
            graph_times.append(_ok(cudart.cudaEventElapsedTime(start, end)))
        return statistics.median(raw_times), statistics.median(graph_times)

    def profile_layers(self, iters: int = 10) -> tuple[float, list[tuple[float, str]]]:
        class _Prof(trt.IProfiler):
            def __init__(self) -> None:
                trt.IProfiler.__init__(self)
                self.times: dict[str, list[float]] = defaultdict(list)

            def report_layer_time(self, name: str, ms: float) -> None:
                self.times[name].append(ms)

        prof = _Prof()
        self.context.profiler = prof
        for _ in range(iters):
            self.context.execute_async_v3(int(self.stream))
        _ok(cudart.cudaStreamSynchronize(self.stream))
        ranked = sorted(((sum(v) / len(v), k) for k, v in prof.times.items()), reverse=True)
        return sum(t for t, _ in ranked), ranked


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cmd = args[0]
    engine = Path(args[1])
    gpu = int(args[2])
    verbose = args[3] == "1"
    sess = Session(engine, gpu=gpu, verbose=verbose)

    if cmd == "check":
        x = np.load(args[4])
        y = sess.run(x)
        np.save(args[5], y)
        return 0

    if cmd == "bench":
        h, w = int(args[4]), int(args[5])
        do_prof = len(args) > 6 and args[6] == "1"
        x = np.random.default_rng(0).standard_normal((1, 3, h, w), dtype=np.float32)
        y = sess.run(x)
        # Constant-frame finite check
        nans = {}
        for lbl, val in [("0.0", 0.0), ("0.5", 0.5)]:
            yc = sess.run(np.full((1, 3, h, w), val, dtype=np.float32))
            nans[lbl] = bool(np.isnan(yc).any() or np.isinf(yc).any())
        sess.run(x)
        raw_ms, graph_ms = sess.bench_ms()
        print(
            f"BENCH {engine.name} ({w}x{h} -> {y.shape[3]}x{y.shape[2]}): "
            f"raw={raw_ms:.2f}ms ({1000.0/raw_ms:.1f} FPS) | "
            f"cuda_graph={graph_ms:.2f}ms ({1000.0/graph_ms:.1f} FPS) | const_nan={nans}",
            flush=True,
        )
        if do_prof:
            tot, ranked = sess.profile_layers()
            print(f"PROFILE total={tot:.2f}ms ({len(ranked)} layers):", flush=True)
            buckets: dict[str, float] = defaultdict(float)
            counts: dict[str, int] = defaultdict(int)
            for ms, nm in ranked:
                if "window_qkv_rope" in nm:
                    k = "Triton: window_qkv_rope"
                elif "unwindow_proj_fc1" in nm:
                    k = "Triton: unwindow_proj_fc1"
                elif "flat_proj_fc1" in nm:
                    k = "Triton: flat_proj_fc1"
                elif "dwconv_fc2_res" in nm:
                    k = "Triton: dwconv_fc2_res"
                elif "rmsnorm_eq" in nm or "rmsnorm_pool" in nm or "dict_dnorm_ekv" in nm:
                    k = "Triton: dict prep"
                elif "flash_attn" in nm or "dict_read_attn" in nm or "dict_expand_attn" in nm or "mha" in nm.lower() or "attention" in nm.lower():
                    k = "TRT FlashAttention"
                elif "upsampler" in nm:
                    k = "PixelShuffle4x Upsampler"
                elif "stem_full" in nm or "conv_first" in nm or "conv_after" in nm or "pre/" in nm or "base_2x" in nm or "output/" in nm:
                    k = "Stem / ConvAfter / Skip"
                else:
                    k = "Other / Shuffle / Cast"
                buckets[k] += ms
                counts[k] += 1
            for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]):
                print(f"  {k:34s}: {v:6.2f} ms ({100*v/max(tot,1e-6):5.1f}%) [{counts[k]:3d}]", flush=True)
            print("  Top 15 individual layers:", flush=True)
            for ms, nm in ranked[:15]:
                short = nm if len(nm) <= 85 else nm[:41] + "..." + nm[-41:]
                print(f"    {ms:6.3f} ms | {short}", flush=True)
        return 0

    if cmd == "test":
        from PIL import Image

        img = Image.open(args[4]).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = arr.transpose(2, 0, 1)[None, ...]
        y = sess.run(x)
        raw_ms, graph_ms = sess.bench_ms()
        out = np.clip(y[0].transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(out).save(args[5])
        print(
            f"Saved {args[5]} ({out.shape[1]}x{out.shape[0]}) | "
            f"raw={raw_ms:.2f}ms ({1000.0/raw_ms:.1f} FPS) | "
            f"cuda_graph={graph_ms:.2f}ms ({1000.0/graph_ms:.1f} FPS)"
        )
        return 0

    raise SystemExit(f"Unknown runner command: {cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
