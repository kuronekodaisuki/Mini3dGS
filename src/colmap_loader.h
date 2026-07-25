// colmap_loader.h — COLMAP sparse再構成 (バイナリ形式) の読み込み
// cameras.bin / images.bin / points3D.bin
#pragma once
#include "rasterizer.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>

namespace colmap {

struct Point3D {
  float xyz[3];
  uint8_t rgb[3];
};

struct Sparse {
  std::vector<Camera> cameras;   // 登録画像ごと (内部パラメータ展開済み)
  std::vector<Point3D> points;
};

namespace detail {

template <typename T>
T read(FILE* f) {
  T v;
  if (fread(&v, sizeof(T), 1, f) != 1)
    throw std::runtime_error("COLMAPファイルの読み込みに失敗 (途中で終端)");
  return v;
}

inline std::string read_name(FILE* f) {
  std::string s;
  for (;;) {
    int c = fgetc(f);
    if (c == EOF) throw std::runtime_error("画像名の読み込みに失敗");
    if (c == '\0') break;
    s.push_back((char)c);
  }
  return s;
}

struct CamIntrin {
  int width, height;
  float fx, fy, cx, cy;
};

// クォータニオン(w,x,y,z) → 回転行列 (行優先)
inline void qvec_to_R(const double q[4], float R[9]) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double n = std::sqrt(w*w + x*x + y*y + z*z);
  const double iw = w/n, ix = x/n, iy = y/n, iz = z/n;
  R[0] = (float)(1 - 2*(iy*iy + iz*iz));
  R[1] = (float)(2*(ix*iy - iw*iz));
  R[2] = (float)(2*(ix*iz + iw*iy));
  R[3] = (float)(2*(ix*iy + iw*iz));
  R[4] = (float)(1 - 2*(ix*ix + iz*iz));
  R[5] = (float)(2*(iy*iz - iw*ix));
  R[6] = (float)(2*(ix*iz - iw*iy));
  R[7] = (float)(2*(iy*iz + iw*ix));
  R[8] = (float)(1 - 2*(ix*ix + iy*iy));
}

} // namespace detail

// COLMAPカメラモデルID → パラメータ数
inline int camera_model_num_params(int model_id) {
  switch (model_id) {
    case 0: return 3;   // SIMPLE_PINHOLE: f, cx, cy
    case 1: return 4;   // PINHOLE: fx, fy, cx, cy
    case 2: return 4;   // SIMPLE_RADIAL: f, cx, cy, k
    case 3: return 5;   // RADIAL: f, cx, cy, k1, k2
    case 4: return 8;   // OPENCV
    case 5: return 8;   // OPENCV_FISHEYE
    case 6: return 12;  // FULL_OPENCV
    case 7: return 5;   // FOV
    case 8: return 4;   // SIMPLE_RADIAL_FISHEYE
    case 9: return 5;   // RADIAL_FISHEYE
    case 10: return 12; // THIN_PRISM_FISHEYE
    default: throw std::runtime_error("未知のCOLMAPカメラモデルID: " + std::to_string(model_id));
  }
}

inline Sparse load_sparse(const std::string& sparse_dir) {
  Sparse out;

  // ---------- cameras.bin ----------
  std::map<uint32_t, detail::CamIntrin> intrinsics;
  {
    const std::string path = sparse_dir + "/cameras.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("開けません: " + path);
    const uint64_t num = detail::read<uint64_t>(f);
    for (uint64_t i = 0; i < num; i++) {
      const uint32_t cam_id = detail::read<uint32_t>(f);
      const int model_id = detail::read<int32_t>(f);
      const uint64_t width = detail::read<uint64_t>(f);
      const uint64_t height = detail::read<uint64_t>(f);
      const int np = camera_model_num_params(model_id);
      std::vector<double> params(np);
      for (int k = 0; k < np; k++) params[k] = detail::read<double>(f);

      detail::CamIntrin ci;
      ci.width = (int)width; ci.height = (int)height;
      if (model_id == 1) {                       // PINHOLE
        ci.fx = (float)params[0]; ci.fy = (float)params[1];
        ci.cx = (float)params[2]; ci.cy = (float)params[3];
      } else if (model_id == 0) {                // SIMPLE_PINHOLE
        ci.fx = ci.fy = (float)params[0];
        ci.cx = (float)params[1]; ci.cy = (float)params[2];
      } else if (model_id == 2 || model_id == 3) {
        // SIMPLE_RADIAL / RADIAL: 歪み係数を無視 (警告)
        ci.fx = ci.fy = (float)params[0];
        ci.cx = (float)params[1]; ci.cy = (float)params[2];
        fprintf(stderr,
          "[警告] カメラ%u はモデルID %d (radial歪みあり)。歪み係数を無視します。\n"
          "       精度を上げるには `colmap image_undistorter` でPINHOLE化してください。\n",
          cam_id, model_id);
      } else {
        fclose(f);
        throw std::runtime_error(
          "カメラモデルID " + std::to_string(model_id) + " は未対応です。"
          "`colmap image_undistorter` でPINHOLEに変換してください。");
      }
      intrinsics[cam_id] = ci;
    }
    fclose(f);
  }

  // ---------- images.bin ----------
  {
    const std::string path = sparse_dir + "/images.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("開けません: " + path);
    const uint64_t num = detail::read<uint64_t>(f);
    for (uint64_t i = 0; i < num; i++) {
      detail::read<uint32_t>(f);  // image_id
      double qvec[4], tvec[3];
      for (int k = 0; k < 4; k++) qvec[k] = detail::read<double>(f);
      for (int k = 0; k < 3; k++) tvec[k] = detail::read<double>(f);
      const uint32_t cam_id = detail::read<uint32_t>(f);
      const std::string name = detail::read_name(f);
      const uint64_t num_p2d = detail::read<uint64_t>(f);
      // points2D は学習に不要なので読み飛ばす (x,y double + point3D_id uint64)
      if (fseek(f, (long)(num_p2d * (8 + 8 + 8)), SEEK_CUR) != 0)
        throw std::runtime_error("points2Dのスキップに失敗");

      auto it = intrinsics.find(cam_id);
      if (it == intrinsics.end())
        throw std::runtime_error("images.bin が未知の camera_id を参照: " + std::to_string(cam_id));
      Camera cam;
      cam.width = it->second.width;
      cam.height = it->second.height;
      cam.fx = it->second.fx; cam.fy = it->second.fy;
      cam.cx = it->second.cx; cam.cy = it->second.cy;
      detail::qvec_to_R(qvec, cam.R);
      for (int k = 0; k < 3; k++) cam.t[k] = (float)tvec[k];
      cam.name = name;
      out.cameras.push_back(cam);
    }
    fclose(f);
  }

  // ---------- points3D.bin ----------
  {
    const std::string path = sparse_dir + "/points3D.bin";
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("開けません: " + path);
    const uint64_t num = detail::read<uint64_t>(f);
    out.points.reserve(num);
    for (uint64_t i = 0; i < num; i++) {
      detail::read<uint64_t>(f);  // point3D_id
      Point3D p;
      for (int k = 0; k < 3; k++) p.xyz[k] = (float)detail::read<double>(f);
      for (int k = 0; k < 3; k++) p.rgb[k] = detail::read<uint8_t>(f);
      detail::read<double>(f);    // error
      const uint64_t track_len = detail::read<uint64_t>(f);
      if (fseek(f, (long)(track_len * 8), SEEK_CUR) != 0)  // (image_id, point2D_idx) ×track
        throw std::runtime_error("trackのスキップに失敗");
      out.points.push_back(p);
    }
    fclose(f);
  }

  return out;
}

} // namespace colmap
