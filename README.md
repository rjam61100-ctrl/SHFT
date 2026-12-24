# SHFT — SparseHybrid Fine Tuning (Pure Vulkan 1.3 LLM Training Engine)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3%20%2F%20SPIR--V%201.6-red.svg)](https://www.vulkan.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-green.svg)](https://en.cppreference.com/w/cpp/20)

**SHFT (SparseHybrid Fine Tuning)** is a zero-framework, pure **Vulkan 1.3 + GLSL/SPIR-V 1.6 + C++20** LLM fine-tuning engine with a native **Tauri 2** desktop application (**FT Studio**), built from scratch without PyTorch, CUDA, or ROCm runtime dependencies.

Designed for **AMD Unified Memory (UMA)** APUs (such as AMD Ryzen AI Max / Radeon 8060S) as well as standard Vulkan 1.3 GPUs, SHFT combines **2-Stage Prefix Freeze**, **Integrated Recycling Manager (IRM)** async INT8 activation streaming, **Adaptive-Rank LoRA**, **Fixed-Cap Top-k Token Sparsity**, and hand-tuned **RDNA 3.5 / Cooperative Matrix (WMMA)** compute kernels — achieving up to **20.0x–27.6x speedup** (up to **1,936 tok/s**) on full **Qwen3.5-4B-Base** (32-layer hybrid Gated DeltaNet + Gated GQA) fine-tuning.

---

## Key Features

- **Zero-Framework Vulkan 1.3 Engine**:
  - 100% **Buffer Device Address (BDA)** + Push Constants (zero descriptor-set binding overhead).
  - Multi-chunk `StaticArena` allocator bypassing Windows 2 GiB single-buffer limits across full 24 GiB+ UMA heaps.
  - Native **Safetensors** (BF16/FP16/FP32) and **GGUF v2/v3** (`Q4_0` / `Q4_K`) direct weight loading & export.
- **Native Hybrid Architecture Support (`Qwen3.5-4B-Base`)**:
  - Full 32-layer hybrid engine: **24 Gated DeltaNet (`linear_attention`)** layers + **8 Gated GQA Full Attention** layers (`head_dim=256`, partial RoPE `rotary_dim=64`, zero-centered `1+w` RMSNorm) + **32 SwiGLU MLP** blocks + **248,320-vocab Tied LM Head**.
  - Generic Transformer / Llama-style engine (`verify`, `bench`, `real-mlp`) also included.
- **SHFT Algorithmic Acceleration**:
  - **FMR (Freeze Management Router)**: 2-Stage Freeze locks bottom prefix layers (`--prefix-freeze 16 / 20 / 24`) after Stage 1 warmup and assigns adaptive LoRA ranks (`r_max=16`, `r_low=4`, `0`) with continuous rank-repack scaling.
  - **IRM (Integrated Recycling Manager)**: Caches INT8 group-quantized boundary activations $y_{L_c}$ with EMA+1.1× safety margin and prefetches them asynchronously via a dedicated Vulkan Transfer Queue + Timeline Semaphores.
  - **Fixed-Cap Top-k Token Sparsity**: Deterministic 256-thread **Parallel Bitonic Sort** ($O(\log^2 T)$) selects top-$k$ tokens for the LoRA branch while keeping the base path dense (zero loss spike).
  - **8-bit Interleaved AdamW State**: Rank-shrink-invariant 68B/64-elem quantized optimizer option + fused global gradient norm clipping & NaN/Inf skip guard.
- **Hand-Tuned Vulkan Compute Kernels (16 SPIR-V 1.6 Shaders)**:
  - **128×128×32 WMMA GEMM (`dequant_gemm_coop.comp`)**: `VK_KHR_cooperative_matrix` (FP16→FP32 Acc), 2D L2/MALL cache swizzling (`GROUP_N=8`), `uvec4` 128-bit loads + `uvec2` packed LDS stores, register-prefetched software pipelining, direct hardware `coopMatStore`, and dynamic Split-K (reaches **22.9 TFLOPS** on Radeon 8060S).
  - **Zero-Spill FlashAttention-2 (`tiled_gqa_fwd.comp`, `tiled_gqa_bwd.comp`)**: Wave32 subgroup-split `D<=256` (8 floats/lane, 0 VGPR spill, 16 KiB LDS) — **18.3x faster Fwd / 46.8x faster Bwd**.
  - **Zero-Barrier Wave32 Gated DeltaNet BPTT (`deltanet_bwd_w32.comp`)**: 1 Wave32 subgroup per WG, **0 workgroup `barrier()` instructions**, hardware `subgroupAdd`/`subgroupBroadcast`, lane-private packed FP16 `uvec4` LDS `S_dec` (`CS=8`), FP16 checkpoints — **9.1x faster**.
  - **In-Place FP16 `CE_CHUNK=1024` + 4-way Split-K Tied LM Head**: Masked token packing aligned to 128-row boundaries, loss-scaled FP16 `dLogits` (`64×`), vectorized `vec4` Cross-Entropy.
  - **Split-T Hardware `atomicAdd` LoRA Backward (`lora_bwd.comp`)**: Rank-fused Stage 0 and Split-T Stage 2/3 saturating all 40 CUs via `VK_EXT_shader_atomic_float`.

---

## Benchmarks (AMD Radeon 8060S, 24 GiB UMA, Windows 11)

**Model**: `Qwen/Qwen3.5-4B-Base` (4.0B params, 32 hybrid layers, 248,320 vocab, `seq_len=512`)  
**Dataset**: Japanese Distillation SFT (`Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`, 128 train / 32 val samples, assistant-only masked CE, `eff_batch=4` = 2,048 tokens/step, cosine LR decay)

### End-to-End Production Fine-Tuning Throughput & Quality

| Configuration | Stage 1 (32L) | Stage 2 (Recycled) | Speedup vs Baseline | Val PPL (`Before: 3.27`) | Peak VRAM | NaN Skips |
|---|---:|---:|---:|---:|---:|---:|
| **Initial v2.0 Baseline** (`B=1`, FP32 scalar GQA/DeltaNet, BF16 GEMM) | `69.1 tok/s` | `128.3 tok/s` (16/32) | `1.0x` / `1.9x` | `3.00` (E1) / `3.15` (E2) | 12.1 GiB | 0 |
| **v2.2 Turbo** (Zero-Spill GQA + 64×128 WMMA + Zero-Recompute) | `287.8 tok/s` | `522.9 tok/s` (16/32) | `4.2x` / `7.6x` | — | 17.5 GiB | 0 |
| **v4.0 Turbo — 50% Freeze** (`--batch 2 --accum 2 --prefix-freeze 16`) | **`558.2 tok/s`** | **`1,073.8 tok/s`** | **`8.1x` / `15.5x`** | **`2.93`** (E1) / **`3.02`** (E2) | 20.4 GiB | 0 |
| **v4.0 Turbo — 62.5% Freeze** (`--batch 2 --accum 2 --prefix-freeze 20`) | **`558.2 tok/s`** | **`1,376.8 tok/s`** (peak `1,391.8`) | **`8.1x` / `20.0x`** | **`2.93`** (E1) / **`3.06`** (E2) | 20.4 GiB | 0 |
| **v4.0 Turbo — 75% Freeze** (`--batch 2 --accum 2 --prefix-freeze 24`) | **`558.2 tok/s`** | **`1,904.5 tok/s`** (peak `1,936.0`) | **`8.1x` / `27.6x`** | **`2.93`** (E1) / **`3.09`** (E2) | 20.4 GiB | 0 |

### Kernel-Level Speedups (`seq=512`, Radeon 8060S)

| Kernel | Before (v2.0) | After (v4.0) | Speedup |
|---|---:|---:|---:|
| GQA Full Attention Fwd (`D=256`) | `54.19 ms` | `2.80 ms/seq` | **19.4x** |
| GQA Full Attention Bwd (`D=256`) | `332.07 ms` | `7.13 ms/seq` | **46.6x** |
| Gated DeltaNet Recurrence Bwd (`CS=8` Wave32) | `46.95 ms` | `5.14 ms/seq` | **9.1x** |
| MLP 3× GEMM Fwd (128×128 WMMA) | `11.52 ms` (6.3 TFLOPS) | `4.22 ms/seq` (17.2 TFLOPS) | **2.7x** |
| Tied 248K LM Head Bwd (FP16-A Split-K WMMA) | — | `28.4 ms/seq` (**22.9 TFLOPS**) | — |
| Fixed-Cap Top-k Selection (`T=1024`) | `~29.4 ms/layer` (serial) | `< 0.02 ms/layer` (Bitonic Sort) | **>1,000x** |

### Numerical Parity & Validation

- **Vulkan Validation Layers (`--validate`)**: **0 errors, 0 warnings** across `verify` and `qwen35-parity`.
- **PyTorch End-to-End Parity (`verify` + `scripts/verify_pytorch.py`)**: **20/20 PASS** — logits `max_abs = 1.43e-6` (`cos = 1.000000`), final updated LoRA parameters after 3 AdamW steps `max_abs <= 7.6e-5`.
- **Qwen3.5-4B-Base 32-Layer Forward Parity vs HuggingFace Transformers (`qwen35-parity` + `scripts/verify_qwen35_parity.py`)**:
  - After Layer 0 (Gated DeltaNet): `cos = 0.999989`
  - After Layer 3 (Gated Full Attention): `cos = 0.999976`
  - Final Norm (32 layers): `cos = 0.999940`
  - Top-1 Next-Token Agreement (248,320 vocab): **96.9% (31/32)**

---

## FT Studio (Tauri 2 Desktop UI)

**FT Studio** (`ft-studio/`) is a native desktop fine-tuning studio built with **Tauri 2 + Rust + React + TypeScript** that wraps the `shft` Vulkan binary directly:

- **One-Click Speed Presets**: Switch between `Balanced 50% (15.5×)`, `Turbo 20x (62.5% Freeze)`, `Ultra 27x (75% Freeze)`, and `Full 32L Dense` with live parameter validation and native folder pickers.
- **Live Telemetry & SVG Charts**: Real-time training loss, gradient norm, validation PPL (`Before → After`), UMA VRAM usage, and throughput (`tok/s`) across the Stage 1 → Stage 2 IRM transition.
- **32-Layer Hybrid Architecture Map**: Visualizes all 32 Qwen3.5 layers (`24 ΔNet + 8 GQA`) with live FMR status (`FROZEN`, `PARTIAL r=4`, `ACTIVE r=16`).
- **GPU Kernel Profiler & Adapter Browser**: Run `shft probe`, `shft qwen35-profile`, `shft verify --validate`, and inspect historical `train_log.csv` runs & exported LoRA adapters.

### Run FT Studio in Development / Build Native Installer

```bash
cd ft-studio
npm install

# Launch native desktop app (requires built ../build/shft or shft.exe)
npm run tauri dev

# Build standalone release binary / installer (MSI / NSIS / AppImage / DMG)
npm run tauri build
```

---

## Requirements

- **GPU & Driver**: Vulkan 1.3 capable GPU with `bufferDeviceAddress`, `synchronization2`, `timelineSemaphore`, `shaderFloat16`, `VK_EXT_shader_atomic_float`, and (recommended for peak speed) `VK_KHR_cooperative_matrix`.
- **Build Tools**:
  - **Vulkan SDK 1.3+** (including `glslc`)
  - **CMake 3.24+** & **Ninja** (or Visual Studio / Make)
  - **C++20 Compiler**: MSVC 2022+ (Windows), GCC 11+ or Clang 14+ (Linux)
- **Optional Python Tools** (only for dataset preparation, parity verification, and HF LoRA evaluation — not required by the C++ engine):
  - `python >= 3.10`, `torch`, `transformers`, `datasets`, `safetensors`, `numpy`

---

## Build

### Windows (MSVC 2022 + Ninja)

```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" or call vcvars64.bat first
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Linux (GCC/Clang + Ninja)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

> **Note**: All 16 GLSL compute shaders in `shaders/` are automatically compiled to SPIR-V 1.6 into `build/shaders/` during the build.

---

## Quick Start

### 1. Probe Hardware Capabilities

```bash
./build/shft probe
```

### 2. Verify Numerical Parity Against PyTorch (with Vulkan Validation)

```bash
./build/shft verify --validate --dump verify_dump
python scripts/verify_pytorch.py e2e verify_dump
```

### 3. Prepare a Tokenized Distillation Dataset for Qwen3.5-4B-Base

```bash
python scripts/prepare_dataset.py
```

### 4. Verify 32-Layer Qwen3.5-4B-Base Forward Parity vs HuggingFace Transformers

```bash
./build/shft qwen35-parity --validate --model /path/to/Qwen3.5-4B-Base --dump qwen35_parity_dump
python scripts/verify_qwen35_parity.py
```

### 5. Profile Per-Kernel GPU Timings

```bash
./build/shft qwen35-profile --model /path/to/Qwen3.5-4B-Base --seq 512 --batch 2
```

### 6. Run Production SHFT Distillation Fine-Tuning

```bash
# Balanced 50% prefix freeze (~1,074 tok/s Stage 2, Val PPL 2.93 / 3.02)
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_qwen35 \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --prefix-freeze 16

# High-speed 62.5% prefix freeze (~1,377 tok/s = 20x speedup, Val PPL 3.06)
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_qwen35_f20 \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --prefix-freeze 20

# Ultra-speed 75% prefix freeze (~1,905 tok/s = 27.6x speedup, Val PPL 3.09)
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_qwen35_f24 \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --prefix-freeze 24
```

### 7. Evaluate Trained LoRA Adapters with HuggingFace Transformers

```bash
python scripts/eval_qwen35.py
```

---

## Repository Structure

```text
SHFT/
├── CMakeLists.txt
├── LICENSE                          # MIT License
├── README.md
├── ft-studio/                       # FT Studio — Native Tauri 2 Desktop UI
│   ├── package.json
│   ├── src/                         # React + TypeScript Studio UI & live SVG telemetry charts
│   └── src-tauri/                   # Rust Tauri 2 backend (process streaming, GPU probe, parser)
├── src/
│   ├── main.cpp                     # CLI entrypoint (probe, verify, real-mlp, bench, qwen35-*)
│   ├── core/
│   │   ├── config.hpp               # Engine & hyperparameter configs
│   │   ├── gpu_types.hpp            # BDA push-constant structs (scalar layout)
│   │   ├── vk_context.{hpp,cpp}     # Vulkan 1.3 device, UMA, WMMA & atomic_float setup
│   │   ├── arena.{hpp,cpp}          # Multi-chunk StaticArena (24 GiB+ UMA)
│   │   └── pipeline.{hpp,cpp}       # SPIR-V compute pipeline manager (subgroup size 32)
│   ├── io/
│   │   ├── safetensors.{hpp,cpp}    # Direct BF16/FP16/FP32 Safetensors loader
│   │   └── gguf.{hpp,cpp}           # Direct GGUF v2/v3 Q4_0 / Q4_K reader & exporter
│   └── engine/
│       ├── fmr.{hpp,cpp}            # Freeze Management Router (2-Stage Freeze + Adaptive-Rank)
│       ├── irm.{hpp,cpp}            # Integrated Recycling Manager (Async Ring + INT8 EMA)
│       ├── scheduler.{hpp,cpp}      # Batched Vulkan command buffers & GPU timestamp profiling
│       ├── shft_engine.{hpp,cpp}    # Generic Transformer SHFT engine (verify / bench / real-mlp)
│       └── qwen35_engine.{hpp,cpp}  # Native 32-layer Qwen3.5-4B-Base hybrid engine
├── shaders/                         # 16 GLSL -> SPIR-V 1.6 compute shaders
│   ├── common_bda.glsl              # BDA buffer refs & BF16/FP16/Q4_0/Q4_K helpers
│   ├── dequant_gemm_coop.comp       # 128x128x32 WMMA GEMM (L2 swizzle, FP16 A/C, Split-K)
│   ├── dequant_gemm.comp            # Register-blocked FP32 fallback GEMM
│   ├── tiled_gqa_fwd.comp           # Zero-Spill Wave32 FlashAttention-2 Forward
│   ├── tiled_gqa_bwd.comp           # Zero-Spill Wave32 FlashAttention-2 Backward
│   ├── deltanet_bwd_w32.comp        # Zero-Barrier Wave32 Gated DeltaNet BPTT Backward
│   ├── qwen35_ops.comp              # RMSNorm, Partial RoPE, Conv1d, DeltaNet Fwd, Vec4 FP16 CE
│   ├── lora_fwd.comp                # Rank-fused Vec4 LoRA Forward
│   ├── lora_bwd.comp                # Split-T atomicAdd Zero-Spill LoRA Backward
│   ├── swiglu.comp                  # SwiGLU Fwd/Bwd
│   ├── rmsnorm_rope.comp            # Fused RMSNorm + RoPE
│   ├── dequant_rmsnorm.comp         # Fused IRM INT8 Unpack + RMSNorm
│   ├── grad_reduce_pass{1,2}.comp   # Global gradient L2 norm + NaN/Inf detection
│   ├── fused_adamw.comp             # Fused FP32 / 8-bit Interleaved AdamW
│   ├── layer_stats_dump.comp        # Layer gradient statistics for FMR
│   └── aux_ops.comp                 # Parallel Bitonic Sort Top-k, IRM quantize, embed, gather/scatter
└── scripts/
    ├── prepare_dataset.py           # Tokenize HuggingFace SFT dataset to binary matrices
    ├── verify_pytorch.py            # 20/20 End-to-End PyTorch parity checker
    ├── verify_qwen35_parity.py      # 32-layer HF Transformers parity checker
    └── eval_qwen35.py               # Merge exported LoRA & compare Japanese generation quality
```

---

## License

This project is released under the [MIT License](LICENSE).
