# SHFT — SparseHybrid Fine Tuning

**SHFT（SparseHybrid Fine Tuning）** は、PyTorch・CUDA・ROCm などの外部 ML フレームワークに依存せず、**Vulkan 1.3 + GLSL/SPIR-V 1.6 + C++20** のみで構築された LLM ファインチューニングエンジンです。デスクトップアプリ **FT Studio（Tauri 2）** を同梱しています。

AMD 統合メモリ（UMA）APU をはじめとする Vulkan 1.3 対応 GPU 上で、**2段階 Freeze（FMR）**・**非同期 INT8 活性化リサイクル（IRM）**・**Adaptive-Rank LoRA**・**Top-k トークンスパース化**・**Cooperative Matrix（WMMA）カーネル** を組み合わせ、省メモリ・高速なファインチューニングを実現します。

---

## 主な特徴

- **ゼロフレームワーク Vulkan 1.3 エンジン**: Buffer Device Address（BDA）と Push Constants のみで動作し、Safetensors（BF16/FP16/FP32）および GGUF v2/v3（`Q4_0` / `Q4_K`）の直接読み込みに対応。
- **ハイブリッドモデル対応（Qwen3.5-4B-Base など）**: Gated DeltaNet と Gated GQA（`head_dim=256`, partial RoPE）を含む 32 層ハイブリッド構成、および汎用 Transformer 構成に対応。
- **FMR（Freeze Management Router）**: ウォームアップ時の勾配ノルムから重要度を自動算出し、下位プレフィックス層の Freeze と層別適応ランク（`r_max` / `r_low` / `0`）を動的に決定。
- **IRM（Integrated Recycling Manager）**: 境界活性化を INT8 グループ量子化して保持し、専用 Transfer Queue と Timeline Semaphore で非同期プリフェッチ。
- **手書き Vulkan コンピュートカーネル**:
  - 128×128×32 WMMA GEMM（16 バイト境界整列 LDS・`mA` ピンポン・FP16-A 高速経路・高速 `accum` エピローグ・Split-K）
  - Wave32 Zero-Spill FlashAttention-2（`D_i` 事前キャッシュ・ハードウェア `exp2`）
  - Wave32 Zero-Barrier Gated DeltaNet Backward（Half-LDS サブチャンク化・`uvec4` チェックポイント読み込み）
  - タイル化 LoRA Backward / Parallel Bitonic Sort Top-k
- **長文コンテキスト対応（`seq=2048`）**: `CKPT_STRIDE=32` および FP16 活性化キャッシュにより 24 GiB UMA 環境で動作。
- **FT Studio（Tauri 2 デスクトップアプリ）**: 日本語ライトテーマ UI。モデル・データセット・プロジェクト設定、リアルタイム勾配/ETA・過学習検知、GPU/CPU 負荷・温度・メモリモニター、完了後の能力ベンチマーク選択およびエクスポート形式選択（GGUF 量子化各種 / Safetensors）を搭載。

---

## 動作環境

- **GPU**: Vulkan 1.3 対応 GPU（`bufferDeviceAddress`, `synchronization2`, `timelineSemaphore`, `shaderFloat16`, `VK_EXT_shader_atomic_float` 必須、`VK_KHR_cooperative_matrix` 推奨）
- **ビルドツール**:
  - Vulkan SDK 1.3+（`glslc` を含む）
  - CMake 3.24+ / Ninja
  - C++20 対応コンパイラ（Windows: MSVC 2022+、Linux: GCC 11+ / Clang 14+）
- **FT Studio ビルド用（任意）**: Node.js / npm、Rust / Cargo
- **データセット準備・検証スクリプト用（任意）**: Python 3.10+（`torch`, `transformers`, `safetensors`, `numpy`）

---

## ビルド方法

### Windows（MSVC 2022 + Ninja）

```powershell
# x64 Native Tools Command Prompt for VS 2022 で実行（または vcvars64.bat を読み込み）
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Linux（GCC / Clang + Ninja）

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

ビルド時に `shaders/` 内の全 GLSL シェーダーが自動的に SPIR-V 1.6 へコンパイルされ、`build/shaders/` に出力されます。

---

## 使い方

### 1. GPU 環境の確認

```bash
./build/shft probe
```

### 2. 数値パリティ検証

```bash
./build/shft verify --validate --dump verify_dump
python scripts/verify_pytorch.py e2e verify_dump
```

### 3. データセットの準備

```bash
# 引数: <出力先> <コンテキスト長> <学習件数> <検証件数>
python scripts/prepare_dataset.py data_qwen35 512 128 32
```

### 4. カーネルプロファイル計測

```bash
./build/shft qwen35-profile --model /path/to/Qwen3.5-4B-Base --seq 512 --batch 2
```

### 5. ファインチューニング実行

```bash
# 動的 Freeze（--prefix-freeze 0 で勾配ノルムから自動決定）
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_shft \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --lr 0.0002 --prefix-freeze 0

# プレフィックス層数を固定指定する場合（例: 16 / 20 / 24）
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_shft_f20 \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --lr 0.0002 --prefix-freeze 20

# 標準 Dense LoRA モード（Freeze / Top-k 無効）
./build/shft qwen35-train \
  --model /path/to/Qwen3.5-4B-Base \
  --data data_qwen35 \
  --out outputs_lora \
  --seq 512 --batch 2 --accum 2 --epochs 2 \
  --train-samples 128 --val-samples 32 \
  --lr 0.0002 --no-freeze --no-topk
```

### 6. 学習結果の評価

```bash
python scripts/eval_qwen35.py outputs_shft data_qwen35
```

### 7. FT Studio（デスクトップアプリ）の起動・ビルド

```bash
cd ft-studio
npm install

# 開発モードで起動（事前に ../build/shft または shft.exe が必要）
npm run tauri dev

# リリースビルド
npm run tauri build
```

---

## ライセンス

[MIT License](LICENSE)
