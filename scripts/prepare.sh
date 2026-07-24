#!/usr/bin/env bash
# prepare.sh — 動画または画像群から学習用データ (COLMAP sparse + PPM画像) を準備する
#
# usage:
#   ./prepare.sh video  input.mp4   workdir  [fps=2]
#   ./prepare.sh images input_dir/  workdir
#
# 必要なツール: ffmpeg, colmap
# 出力:
#   workdir/images/      COLMAP用フレーム (PNG)
#   workdir/images_ppm/  学習用PPM
#   workdir/sparse/0/    COLMAP sparse再構成 (cameras.bin / images.bin / points3D.bin)
#
# 学習:
#   ./mini3dgs_train --images workdir/images_ppm --sparse workdir/sparse/0 --out scene.ply
set -euo pipefail

MODE=${1:?mode (video|images) を指定してください}
INPUT=${2:?入力 (動画ファイル or 画像ディレクトリ) を指定してください}
WORK=${3:?作業ディレクトリを指定してください}
FPS=${4:-2}

command -v ffmpeg >/dev/null || { echo "ffmpegが見つかりません"; exit 1; }
command -v colmap >/dev/null || { echo "colmapが見つかりません (https://colmap.github.io)"; exit 1; }

mkdir -p "$WORK/images" "$WORK/images_ppm"

# ---------- 1. フレーム準備 ----------
if [ "$MODE" = "video" ]; then
  echo "== フレーム抽出 (${FPS}fps) =="
  # ぼけたフレームを避けたい場合はfpsを下げるか、thumbnailフィルタの利用を検討
  ffmpeg -y -loglevel error -i "$INPUT" -vf "fps=$FPS" -qmin 1 -q:v 1 "$WORK/images/frame_%05d.png"
  MATCHER=sequential_matcher   # 動画は連続フレームなので逐次マッチで高速化
elif [ "$MODE" = "images" ]; then
  echo "== 画像コピー =="
  i=0
  shopt -s nullglob nocaseglob
  for f in "$INPUT"/*.{jpg,jpeg,png}; do
    cp "$f" "$WORK/images/"
    i=$((i+1))
  done
  shopt -u nullglob nocaseglob
  [ "$i" -gt 0 ] || { echo "画像が見つかりません"; exit 1; }
  MATCHER=exhaustive_matcher   # 順不同の写真は総当たりマッチ
else
  echo "modeは video か images"; exit 1
fi

N=$(ls "$WORK/images" | wc -l)
echo "フレーム数: $N"
[ "$N" -ge 3 ] || { echo "最低3枚必要です"; exit 1; }

# ---------- 2. COLMAP (姿勢推定 + sparse点群) ----------
# SIMPLE_PINHOLE: 歪みなしを仮定 (スマホ広角等で歪みが大きい場合は下のOPENCV+undistort手順を使う)
echo "== COLMAP feature_extractor =="
colmap feature_extractor \
  --database_path "$WORK/db.db" \
  --image_path "$WORK/images" \
  --ImageReader.camera_model SIMPLE_PINHOLE \
  --ImageReader.single_camera 1

echo "== COLMAP $MATCHER =="
colmap "$MATCHER" --database_path "$WORK/db.db"

echo "== COLMAP mapper =="
mkdir -p "$WORK/sparse"
colmap mapper \
  --database_path "$WORK/db.db" \
  --image_path "$WORK/images" \
  --output_path "$WORK/sparse"

[ -f "$WORK/sparse/0/points3D.bin" ] || { echo "COLMAPの再構成に失敗しました (画像のオーバーラップ不足など)"; exit 1; }

# レンズ歪みが大きい場合の代替手順 (コメント解除して使用):
#   feature_extractorの --ImageReader.camera_model を OPENCV にした上で、
#   colmap image_undistorter --image_path "$WORK/images" --input_path "$WORK/sparse/0" \
#     --output_path "$WORK/undistorted" --output_type COLMAP
#   → 学習には $WORK/undistorted/images と $WORK/undistorted/sparse を使う
#     (undistorted/imagesも下と同様にPPM変換すること)

# ---------- 3. 学習用PPM変換 ----------
echo "== PPM変換 =="
for f in "$WORK/images"/*; do
  base=$(basename "$f")
  ffmpeg -y -loglevel error -i "$f" "$WORK/images_ppm/${base%.*}.ppm"
done

echo ""
echo "準備完了。学習コマンド:"
echo "  ./mini3dgs_train --images $WORK/images_ppm --sparse $WORK/sparse/0 --out scene.ply"
