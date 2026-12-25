# fdat-rd4-convert

Turns an **FDAT-RD4** checkpoint (`.safetensors` or `.pth`, both `unshuffle` and `resize`/`mitchell` stems, v3 `4.16M` and legacy v2 `2.86M`) into a standalone **TensorRT 11.x** `.engine` with custom **AOT-compiled Triton GPU kernels** embedded directly inside the engine file.

`SlowGain ×4`, per-row Q/K WeightNorm, and `LayerScale` are folded losslessly at export time (0.0 ms runtime overhead). Zero external plugin DLLs are required at inference time — built engines load directly in VapourKit, vsmlrt, or any TensorRT 11.x host matching the build GPU and TRT version.

## Usage

Run `install_venv.bat` once, then `run.bat`:

```bat
run.bat model.safetensors --size 720x540 --benchmark
run.bat model.safetensors --size 720x540 --precision bf16 --benchmark
run.bat model.safetensors --size 1280x720 --benchmark
run.bat model.safetensors --min 240x240 --opt 720x540 --max 1260x720
run.bat model.safetensors --size 720x540 --test frame.png
```

*(Default precision is `fp16` — 7–9 dB closer to FP32 and slightly faster than `bf16` on FDAT-RD4.)*

## Benchmarks (RTX 4080, TensorRT 11.2.1.2, Idle GPU)

| Model | Resolution | Precision | Engine Size | Build Time | Latency (CUDA Graph) | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FDAT-RD4 v3 (`4.12M`, unshuffle)** | `720×540 → 1440×1080` | **FP16** | 27.91 MiB | 24.0 s | **21.86 ms** | **45.7 FPS** |
| **FDAT-RD4 v3 (`4.16M`, mitchell)** | `720×540 → 1440×1080` | **FP16** | 27.95 MiB | 12.5 s | **21.83 ms** *(21.58 raw)* | **45.8 FPS** *(**~58 FPS** VapourKit 2-stream)* |
| **FDAT-RD4 v3 (`4.16M`, mitchell)** | `720×540 → 1440×1080` | BF16 | 27.42 MiB | 9.9 s | **22.21 ms** | **45.0 FPS** |
| **FDAT-RD4 v3 (`4.16M`, mitchell)** | `1280×720 → 2560×1440` | **FP16** | 34.40 MiB | 14.5 s | **56.67 ms** | **17.6 FPS** |
| Legacy FDAT-RD4 v2 (`2.86M`, mitchell) | `720×540 → 1440×1080` | FP16 | 16.93 MiB | 23.4 s | 16.23 ms | 61.6 FPS |

## Embedded AOT Triton Kernels (all 0 local-memory spills)

1. `window_qkv_rope`: FP32 `RMSNorm` + shifted/unshifted `(10,30)/(30,10)` window gather + pre-scaled QKV MMAs + in-register 2D RoPE directly into TRT FlashAttention `(NW, 4, 300, 32)` layout.
2. `unwindow_proj_fc1` / `flat_proj_fc1`: Unwindow + shift-crop + head-merge + `proj` (folded `ls1`) + residual add + FP32 `RMSNorm` + planar `(PLANES, H, W, 64)` FFN `fc1` (`u` and `SiLU(v)`).
3. `dwconv_fc2_res` / `dwconv_fc2_res_group`: 1D row-strip `(1×64, 8 warps)` planar 3×3 `DWConv(u) * SiLU(v)` + `fc2` (folded `ls2`) + residual add (+ group residual on block 3).
4. `rmsnorm_eq`, `rmsnorm_pool{3,5}x{3,5}_rkv`, `dict_dnorm_ekv`: Fused FP32 `RMSNorm` + `3×3` / `5×5` pooled-KV 128/64-token dictionary prep directly into TRT FlashAttention layout.
5. `silu`, `ps2_silu`, `ps2_silu_cat`, `ps2_crop_add_fp32`: Coalesced `tl.interleave` fused stem activation, `PixelShuffle(2) + SiLU + stem_full concat`, and `PixelShuffle(2) + crop + FP32 cast + base_2x skip add` (100% SM occupancy, zero TRT FP16 Myelin serialization bloat).
