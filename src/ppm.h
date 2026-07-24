// ppm.h — P6 (binary) PPMローダー。外部ライブラリ依存を避けるため自前実装。
// 学習用画像は scripts/prepare.sh が ffmpeg でPPMに変換して用意する。
#pragma once
#include <cstdio>
#include <cstdint>
#include <cctype>
#include <string>
#include <vector>
#include <stdexcept>

namespace ppm {

struct Image {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;  // H*W*3 interleaved
};

namespace detail {
// 空白とコメント(#...改行)を読み飛ばして次の整数を読む
inline int next_int(FILE* f) {
  int c;
  for (;;) {
    c = fgetc(f);
    if (c == EOF) throw std::runtime_error("PPMヘッダが不完全です");
    if (c == '#') { while ((c = fgetc(f)) != EOF && c != '\n') {} continue; }
    if (!isspace(c)) break;
  }
  int v = 0;
  bool any = false;
  while (c != EOF && isdigit(c)) { v = v * 10 + (c - '0'); any = true; c = fgetc(f); }
  if (!any) throw std::runtime_error("PPMヘッダの数値の解析に失敗");
  return v;
}
} // namespace detail

inline Image load(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("開けません: " + path);
  char magic[3] = {0};
  if (fread(magic, 1, 2, f) != 2 || magic[0] != 'P' || magic[1] != '6') {
    fclose(f);
    throw std::runtime_error(path + " はP6形式のPPMではありません");
  }
  Image img;
  try {
    img.width = detail::next_int(f);
    img.height = detail::next_int(f);
    const int maxval = detail::next_int(f);
    if (maxval != 255) { fclose(f); throw std::runtime_error("maxval=255のPPMのみ対応: " + path); }
  } catch (...) { fclose(f); throw; }
  // next_intはmaxval直後の空白1文字を消費済み
  const size_t bytes = (size_t)img.width * img.height * 3;
  img.rgb.resize(bytes);
  if (fread(img.rgb.data(), 1, bytes, f) != bytes) {
    fclose(f);
    throw std::runtime_error("PPMピクセルデータの読み込みに失敗: " + path);
  }
  fclose(f);
  return img;
}

// 整数倍ボックスフィルタ縮小 (factor=1はそのまま)
inline Image downscale(const Image& in, int factor) {
  if (factor <= 1) return in;
  Image out;
  out.width = in.width / factor;
  out.height = in.height / factor;
  out.rgb.resize((size_t)out.width * out.height * 3);
  const int f2 = factor * factor;
  for (int y = 0; y < out.height; y++) {
    for (int x = 0; x < out.width; x++) {
      int acc[3] = {0, 0, 0};
      for (int dy = 0; dy < factor; dy++) {
        const uint8_t* row = &in.rgb[((size_t)(y*factor+dy) * in.width + (size_t)x*factor) * 3];
        for (int dx = 0; dx < factor; dx++)
          for (int c = 0; c < 3; c++) acc[c] += row[dx*3+c];
      }
      uint8_t* o = &out.rgb[((size_t)y * out.width + x) * 3];
      for (int c = 0; c < 3; c++) o[c] = (uint8_t)(acc[c] / f2);
    }
  }
  return out;
}

inline void save(const std::string& path, int W, int H, const uint8_t* rgb) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("書き込めません: " + path);
  fprintf(f, "P6\n%d %d\n255\n", W, H);
  fwrite(rgb, 1, (size_t)W*H*3, f);
  fclose(f);
}

} // namespace ppm
