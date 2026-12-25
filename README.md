# FDAT-RD4 — Fast 2× Anime/Video SR (traiNNer-redux + Spandrel/chaiNNer + TensorRT)

**FDAT-RD4** is a ~4.17M-parameter (`4.13M` unshuffle) 2× super-resolution transformer designed from the ground up for fast, high-quality video upscaling on TensorRT 11.x.

Compared to FDAT and FDAT-RD3, FDAT-RD4 cuts legacy overhead (`FastChannelAttention`, `SimplifiedAIM`, dense group-tail convolutions, `ConvTranspose2d`, and 2.88M-param relative-position bias tables), reinvests the budget into 15 shifted `(10×30)`/`(30×10)` 2D-RoPE spatial blocks + 5 pooled global dictionary blocks + SwiGLU `GatedConvFFN` + a full-resolution edge skip (`stem_full`), and ships with an ahead-of-time Triton → TensorRT 11.2 engine converter that runs at **~58 FPS** in real-world playback/encoding (`720×540 → 1440×1080`, VapourKit 2 streams, FP16 on RTX 4080; ~45.8 FPS single-stream) with **zero external plugin DLLs**.

| Folder | What it is |
| :--- | :--- |
| `traiNNer-redux/` | Self-contained architecture file + ready-to-edit L1 (`unshuffle` & `mitchell`) and GAN training configs |
| `spandrel/` | Spandrel architecture package + one-click installer (chaiNNer, VapourSynth/vs-mlrt tooling, Python) |
| `converter/` | `fdat-rd4-convert`: checkpoint → self-contained TensorRT 11.2 `.engine` (custom zero-spill Triton kernels embedded, **no plugin DLLs**) |

---

## Benchmarks & Evolution (`FDAT` → `FDAT-RD3` → `FDAT-RD4`)

### 2× Anime L1 Benchmark (200k iters, identical dataset & seed, RTX 4080)

| Architecture | Params | Val PSNR | Val SSIM | Val TOPIQ | Active Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FDAT** (`medium_aligned`, unshuffle) | `4.56M` | `27.0930 dB` | `0.8844` | `0.8028` | ~`10.2 hr` |
| **FDAT-RD3** (`medium`, mitchell) | `7.77M` | `27.0644 dB` | `0.8840` | `0.8011` | ~`8.7 hr` |
| **FDAT-RD4** (`v3`, mitchell) | **`4.17M`** | **`27.1578 dB`** *(best `27.1640`)* | **`0.8854`** | **`0.8076`** | ~`9.4 hr` |

### TensorRT 11.2.1.2 Inference (RTX 4080, FP16, standalone `.engine`, idle GPU)

| Resolution | Single-Stream Latency | Throughput (Single-Stream / VapourKit 2-Stream) | Engine Size | PyTorch Parity |
| :--- | :---: | :---: | :---: | :---: |
| `720×540 → 1440×1080` | ~`21.8 ms` | `~45.8 FPS` / **~`58 FPS`** | `27.9 MiB` | `96.2 dB` |
| `1280×720 → 2560×1440` | ~`56.7 ms` | `~17.6 FPS` | — | — |

### What Changed in FDAT-RD4

| Component | FDAT / FDAT-RD3 | **FDAT-RD4 (v3)** |
| :--- | :--- | :--- |
| **Stem & Skip** | `PU(2)` or `FixedResize2x + PU(4)`, no image skip | `FixedResize2x` (`mitchell`, etc.) or `PU(2)` **+ `stem_full` (`Conv3×3→16 + SiLU`) full-res LR edge skip + direct 2× image-space residual skip (`base_2x`)** |
| **Trunk Layout** | 4 groups × 6 = 24 blocks (`S, C` or `S, C, D`) + 4 dense group-tail `Conv3×3`s | **5 groups × 4 = 20 flat sequence-resident blocks (`S, S, S, D`)** — 15 spatial + 5 dictionary, zero intermediate NCHW transposes |
| **Spatial Attention** | Unshifted `8×8` or `(10,30)` with learned bias tables (`2.88M` params in RD3) | **`(10,30)/(30,10)` cycling `[H, V, H-shift, V-shift]`** mask-free half-window shifts + **half-split 2D RoPE** (`0` bias params, bias-free FlashAttention) |
| **Global Context** | Channel attention + unpooled full-res dictionary (RD3) | Channel attention removed; **`PooledDictionaryCrossAttention`** (`128` tokens, zero-transpose NHWC `3×3` pooled K/V, `d_norm` RMSNorm — 100% FP16-safe at 4K) |
| **Norm / AIM / FFN** | `LayerNorm` + parallel `DWConv` + `SimplifiedAIM` + ungated `SimplifiedFFN` | **`RMSNorm`** + export-folded `LayerScale(0.1)` + SwiGLU **`GatedConvFFN`** (`DWConv3×3(u) * SiLU(v)`), AIM removed |
| **Training Conditioning** | Standard | Power-of-two **`SlowGain ×4`** + per-row **Q/K WeightNorm** (losslessly folded to `0.0 ms` at load/export) |
| **Upsampler (`×4`)** | `ConvTranspose2d` / `ConvTranspose4x2` | Native progressive **`PixelShuffle4x`** (`Conv3×3→PS2→SiLU→cat(stem_full)→Conv3×3→PS2`) |

---

## 1. Training in `traiNNer-redux`

1. Copy `traiNNer-redux\traiNNer\archs\fdat_rd4_arch.py` into your `traiNNer-redux\traiNNer\archs\` folder.
   (`traiNNer-redux` auto-registers every `*_arch.py`; registered names: `FDAT-RD4`, `fdat_rd4`, `fdat_rd4_medium`, `FDATRD4`.)
2. Copy `traiNNer-redux\options\train\FDAT-RD4\` into your `options\train\` folder.
3. Edit the `D:\path\to\...` dataset paths (and `name:`), then run:
   ```bat
   python train.py --auto_resume -opt options\train\FDAT-RD4\2x_FDAT_RD4_MITCHELL_L1.yml
   ```

### Stems (baked into the checkpoint)

| Config | Stem | Best for |
| :--- | :--- | :--- |
| `2x_FDAT_RD4_L1.yml` | `unshuffle` (default) | General 2× SR |
| `2x_FDAT_RD4_MITCHELL_L1.yml` | `resize` + `mitchell` | **Video / anime.** Pre-resizes LR 2× with a zimg-exact Mitchell kernel and reuses it as the direct 2× image-space skip, suppressing frame-to-frame shimmer on scrolling text and fine panning lines. Other kernels: `bicubic`, `catmull_rom`, `spline16`, `spline36`, `spline64`, `lanczos`. |
| `2x_FDAT_RD4_MITCHELL_GAN.yml` | `resize` + `mitchell` | Stage-2 GAN fine-tuning from a completed L1 checkpoint (wavelet-masked `dunet` + R1 regularization). |

### Training Defaults (tuned on 16 GB RTX 4080)
- **L1:** BF16 AMP, `use_compile: false`, `lq_size: 120` (exact multiple of `pad=60` in LR → 0% pad waste), `batch_size_per_gpu: 16` (~7.7 GB VRAM), AdamW `lr: 2e-4`, MultiStepLR `[100k, 125k, 150k, 175k]`, `200,000` iters (~9.4 h). `bs: 8, lq_size: 180` fits in ~8.6 GB.
- **GAN:** `lq_size: 240`, `batch_size_per_gpu: 4`, `accum_iter: 2`, `lr: 1e-4`, `dunet` + `r1_gamma: 0.005`, wavelet-masked GAN loss.
- Checkpoints are saved *unfolded* (`SlowGain ×4` + Q/K WeightNorm training params). Spandrel and the TRT converter fold them automatically and losslessly — no manual conversion needed.
- Training is pure PyTorch (no custom CUDA extensions required to train).

---

## 2. Spandrel / chaiNNer

Run the installer with the Python environment that owns the `spandrel` install you want to patch:

```bat
:: chaiNNer (default Windows install)
"%APPDATA%\chaiNNer\python\python\python.exe" spandrel\install_spandrel.py

:: Any other venv (e.g. traiNNer-redux)
path\to\venv\Scripts\python.exe spandrel\install_spandrel.py

:: Or target a spandrel directory directly
python spandrel\install_spandrel.py "C:\path\to\site-packages\spandrel"
```

This copies `FDATRD4` into `spandrel\architectures\` and registers it in `main_registry.py` (creates a `.bak`; idempotent). Restart chaiNNer afterwards. Supports both FP16 and BF16.

---

## 3. Standalone TensorRT 11.2 Engine Converter (`converter/`)

Builds a self-contained `.engine` with FDAT-RD4's 10 zero-spill Triton kernels compiled ahead-of-time and embedded directly inside the engine — **no external plugin DLLs** needed by VapourKit, `vs-mlrt`, or any TensorRT 11.2 host.

**Requirements:** Windows, NVIDIA RTX 20-series or newer (Ampere / Ada / Blackwell `sm_75`–`sm_120`), recent NVIDIA driver supporting CUDA 13 (R580+), Python 3.11–3.13.

> **RTX 50-series (Blackwell, `sm_120`):** Training and chaiNNer require a PyTorch build with CUDA 12.8+ (`cu128`+). The converter compiles its Triton kernels natively for the local GPU, so `sm_120` works out of the box — just build the `.engine` on the RTX 50 machine itself.

```bat
cd converter
install_venv.bat                         :: one-time setup (TensorRT 11.2.1.2, Triton, cuda-python, CPU torch)
run.bat path\to\model.safetensors --size 720x540 --benchmark
run.bat path\to\model.safetensors --size 1280x720
run.bat path\to\model.safetensors --min 240x240 --opt 720x540 --max 1260x720     :: dynamic shape
run.bat path\to\model.safetensors --size 720x540 --test frame.png               :: upscale a test image
```

- Default precision is **FP16** (faster and higher accuracy than BF16 for FDAT-RD4; `--precision bf16` is also supported).
- Every build runs an isolated self-check against the PyTorch reference (no plugins loaded) plus NaN verification.
- **Note:** TensorRT engines are specific to the GPU model and exact TensorRT version (`11.2.1.2`) they were built on. Fixed sizes can be arbitrary; dynamic `--min/--opt/--max` dimensions should be multiples of `60`.

---

## License

MIT — see [LICENSE](LICENSE).
