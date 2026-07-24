# mini3dgs — 動画/画像から3D Gaussian Splattingを生成するC++/CUDA実装

動画または写真群から3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) のシーンを
学習し、標準的な3DGS形式の `.ply` を出力するコンパクトな実装です。
微分可能ラスタライザ（forward / backward）、Adam最適化、densification を
フルスクラッチのCUDAで実装しています。

パイプラインは公式実装や商用ツールと同じ3段構成です:

```
動画/写真 → ① ffmpeg(フレーム抽出) → ② COLMAP(カメラ姿勢+sparse点群) → ③ 本実装(CUDA学習) → scene.ply
```

①②は外部ツール（標準的な構成）、③が本リポジトリの実装です。

## 必要環境

- NVIDIA GPU + CUDA Toolkit 11.8以降 (nvcc)
- cmake 3.24+ または make
- ffmpeg, COLMAP (https://colmap.github.io) — 前処理にのみ使用

## ビルド

```bash
# cmake
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# または make (nvcc直接)
make ARCH=86   # 例: RTX 30xx=86, RTX 40xx=89, A100=80。省略時はnative
```

ビルド後、まずCPUテストで勾配数学を確認できます（GPU不要）:

```bash
./build/test_gradients   # → ALL GRADIENT CHECKS PASSED
./build/test_train_cpu   # → TRAIN CONVERGENCE TEST PASSED (合成シーンで学習収束を確認)
```

## 使い方

```bash
# 1. 前処理 (動画の場合。2はフレーム抽出fps)
./scripts/prepare.sh video input.mp4 work 2
# 写真群の場合
./scripts/prepare.sh images photos/ work

# 2. 学習
./build/mini3dgs_train \
  --images work/images_ppm \
  --sparse work/sparse/0 \
  --out scene.ply \
  --iters 7000

# 3. scene.ply をビューワーで表示 (gaussian_splat_viewer.html にドロップ)
```

### オプション

| フラグ | 既定値 | 説明 |
|---|---|---|
| `--iters` | 7000 | 学習イテレーション数。30000で品質向上(時間増) |
| `--downscale` | 1 | 画像の整数倍縮小。VRAM不足や高解像度入力時に2〜4 |
| `--max_gaussians` | 2000000 | densificationの上限 |
| `--dump_renders` | 0 | k>0でkイテレーション毎に学習視点のレンダリングをPPM出力(デバッグ) |
| `--seed` | 0 | 乱数シード |

### 撮影のコツ

- 対象の周囲をゆっくり、オーバーラップ大きめ(隣接フレームで7割以上)に撮る
- モーションブラー・露出変動・動く被写体はCOLMAPと学習の両方を劣化させる
- 動画なら `prepare.sh video ... 2`(2fps)程度から。COLMAPが失敗したらfpsを上げる

## 実装の構成

```
src/gs_math.h        共分散の構築/射影/逆行列とその逆伝播 (CPU/CUDA共用)
src/rasterizer.cu    タイルベース微分可能ラスタライザ + Adam (CUDA)
src/rasterizer.h     トレーナーAPI
src/colmap_loader.h  COLMAPバイナリ(cameras/images/points3D.bin)読み込み
src/ppm.h            PPM画像IO (外部ライブラリ依存なし)
src/main.cpp         初期化・学習ループ・densification・PLY保存
tests/test_gradients.cpp  全勾配の数値微分照合 (CPU)
tests/test_train_cpu.cpp  CPU参照実装によるエンドツーエンド学習収束テスト
```

アルゴリズムは論文の手法に忠実です:
3D共分散 Σ=RSSᵀRᵀ → EWAスプラッティングによる2D射影 → タイル分割 +
(タイルID|深度)キーの基数ソート → 前→後αブレンディング、
逆伝播は後→前の再帰的走査。densificationは勾配ノルム閾値で
clone(小)/split(大)、低不透明度プルーン、定期的なopacityリセット。

## 公式実装との差異 (制約)

簡潔さのため以下を簡略化しています。品質は公式実装より下がります:

- **損失はL1のみ** (公式は L1 + D-SSIM。SSIMがないと細部のシャープさが落ちる)
- **SHは0次(DC)のみ** = 視点依存の色(光沢・反射)を表現しない
- **レンズ歪み非対応**: SIMPLE_PINHOLE前提。歪みの大きいレンズは
  `colmap image_undistorter` でPINHOLE化してから学習 (prepare.sh内のコメント参照)
- 露出補正・背景モデルなし

## 検証状況

- 全勾配 (位置/スケール/回転/不透明度/色、およびαブレンディング逆伝播) は
  `tests/test_gradients.cpp` で数値微分と照合済み
- 学習ループ全体 (前処理→ブレンディング→L1→逆伝播→Adam) は、CUDA版と同一の
  数式を使うCPU参照実装 `tests/test_train_cpu.cpp` で合成シーンに対する収束を
  確認済み (ランダム初期化からL1損失85%減・PSNR 26dB超)
- COLMAPローダー・PPM IOは合成データでラウンドトリップ検証済み
- **CUDAカーネルはGPU環境でのコンパイル・実行が未検証です**
  (本コードはGPUのない環境で作成されたため)。
  ビルドエラーや実行時の問題があれば、エラーメッセージとともに報告してください
