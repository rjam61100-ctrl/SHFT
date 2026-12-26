# SHFT — SparseHybrid Fine Tuning

**SHFT（SparseHybrid Fine Tuning）** は、PyTorch・CUDA・ROCm に依存せず、**Vulkan 1.3 + SPIR-V 1.6 + C++20** のみで構築された LLM ファインチューニングエンジンと、デスクトップアプリ **FT Studio（Tauri 2）** です。

---

## すぐ使う（ダウンロードして起動するだけ）

1. [GitHub Releases](https://github.com/rjam61100-ctrl/SHFT/releases/latest) から **`FT Studio_1.0.0_x64-setup.exe`**（または `.msi`）をダウンロードしてインストール
2. **FT Studio** を起動
   - `shft.exe` エンジン・コンパイル済み Vulkan シェーダー（`shaders/*.spv`）・補助スクリプトが同梱されているため、**リポジトリのクローンや C++ ビルドは不要**です
3. モデルフォルダ（Safetensors 形式）・データセット（`.json` / `.jsonl`）・プロジェクトフォルダを指定して **「チューニング開始」** をクリック

> **必要な環境**: Vulkan 1.3 対応 GPU（AMD Radeon / iGPU UMA 等、`bufferDeviceAddress`・`synchronization2`・`timelineSemaphore`・`shaderFloat16`・`VK_EXT_shader_atomic_float` 対応）  
> **任意（データセット自動トークナイズ・能力ベンチマーク・GGUF 書き出し）**: Python 3.10+（`torch`, `transformers`, `safetensors`, `gguf`）および `llama-quantize.exe`

---

## 仕組み（概要）

SHFT は以下の機構を組み合わせて、コンシューマ GPU / 統合メモリ環境での省メモリ・高速ファインチューニングを行います。

- **FMR（2段階 Freeze）**: ウォームアップ時の勾配ノルムから各層の重要度を算出し、下位プレフィックス層の Freeze と層別 LoRA ランク（`r_max=16` / `r_low=4` / `0`）を動的決定
- **IRM（非同期活性化リサイクル）**: 境界活性化を INT8 量子化して保持し、専用 Transfer Queue で非同期プリフェッチ
- **Top-k トークンスパース化**: 重要度の高いトークンのみをバックプロパゲーション対象に絞り計算量を削減
- **手書き Vulkan 1.3 カーネル**:
  - 128×128×32 WMMA（Cooperative Matrix）GEMM（FP16 入力 / FP32 累積、16B 整列 LDS、`mA` ピンポン）
  - Wave32 FlashAttention-2（`D_i` 事前キャッシュ、ハードウェア `exp2`）
  - Wave32 Gated DeltaNet Backward（Half-LDS サブチャンク化、`uvec4` チェックポイント読み込み）
- **長文コンテキスト対応**: `CKPT_STRIDE=32` と FP16 活性化キャッシュで `seq=2048` 学習に対応（24 GiB UMA）
- **実モデルエクスポート**: 学習済み LoRA を PEFT Safetensors、マージ済み Safetensors、量子化 GGUF（`llama-quantize` 連携）で書き出し

---

## 実測値（AMD Radeon 8060S / 24 GiB UMA）

対象モデル: **Qwen3.5-4B-Base**（32層ハイブリッド: Gated DeltaNet + Gated GQA）

### エンドツーエンド学習速度（`seq=512, B=2, accum=2, 128 train / 32 val, 2 epochs`）

初期 Val PPL: **3.27**

| 設定 | 平均スループット | ピーク | Val PPL | NaN |
| --- | ---: | ---: | ---: | ---: |
| Stage 1（32層 Full） | **731.3 tok/s** | — | **2.93** | 0 |
| Stage 2（`--prefix-freeze 20`） | **1,798.4 tok/s** | 1,812.4 tok/s | 3.06 | 0 |
| Stage 2（`--prefix-freeze 24`） | **2,532.9 tok/s** | **2,561.4 tok/s** | 3.09 | 0 |

### 長文コンテキスト（`seq=2048, B=1, accum=4, 128 train / 32 val, 2 epochs`）

- メモリ使用量: `DeviceVRAM = 23.87 GiB`（BaseWeights `7.84 GiB` + ZeroRecomputeAct `10.85 GiB` + WS `2,110.56 MiB`）
- Val PPL: **3.43 → 3.03（E1, 446.5 tok/s） / 3.07（E2, 462.1 tok/s）**、NaN `0`

### 数値検証・エクスポート検証

- PyTorch 数値パリティ検証（`shft verify --validate` + `scripts/verify_pytorch.py e2e`）: **20/20 PASS**（`logits max_abs=1.19e-6, cos=1.000000`、Vulkan Validation エラー `0`）
- GGUF 実エクスポート検証（`Q4_K_M`）: `model-Q4_K_M.gguf`（`2,583.32 MiB`, `tensors=426, fields=45`）

---

## FT Studio の主な機能

- **チューニング画面**: モデル選択（ローカル完全シャード自動検出・事前検証）、データセット（`.json` / `.jsonl` 自動トークナイズ）、コンテキスト長（`512`〜`262114`）・エポック・学習率・SHFT 設定
- **リアルタイム監視**: ステップごとの Loss / 勾配ノルム / スループット / 予想終了時間（ETA）、過学習検知アラート
- **モニター画面**: GPU / CPU 使用率、温度、VRAM / RAM 使用量のリアルタイムグラフ
- **完了後フロー**: 能力ベンチマーク比較（Loss / PPL / Top-1 / Top-5 / 知識・推論選択問題 / 生成比較）、GGUF・Safetensors 形式での実エクスポート

---

## ソースからビルドする場合（開発者向け）

### エンジン（Windows / MSVC 2022 + Ninja + Vulkan SDK 1.3+）

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### CLI 直接実行例

```powershell
.\build\shft.exe probe
.\build\shft.exe qwen35-train --model <MODEL_DIR> --data <DATA_DIR> --out outputs_shft --seq 512 --batch 2 --accum 2 --epochs 2 --train-samples 128 --val-samples 32 --lr 0.0002 --prefix-freeze 0
```

### FT Studio

```powershell
cd ft-studio
npm install
npm run tauri dev
```

---

## ライセンス

[MIT License](LICENSE)
