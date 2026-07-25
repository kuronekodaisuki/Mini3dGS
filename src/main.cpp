// main.cpp — mini3dgs トレーナー
// COLMAP sparse再構成 + 画像群 → 3D Gaussian Splatting (.ply)
//
// usage:
//   mini3dgs_train --images <ppm画像dir> --sparse <colmap sparse/0> --out out.ply
//                  [--iters 7000] [--downscale 1] [--max_gaussians 2000000]
//                  [--dump_renders 0] [--seed 0]
#include "rasterizer.h"
#include "colmap_loader.h"
#include "ppm.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

// ----------------------------------------------------------------
// 引数
// ----------------------------------------------------------------
struct Args {
  std::string images, sparse, out = "out.ply";
  int iters = 7000;
  int downscale = 1;
  size_t max_gaussians = 2000000;
  int dump_renders = 0;     // >0 なら kイテレーション毎にPPMを書き出し
  unsigned seed = 0;
  float lambda_dssim = 0.2f;      // [DSSIM] 0で無効
  float prune_keep = 0.f;         // [PRUNE] 0で無効。0<r<1 で残す割合
  std::string prune_score = "significance";  // [PRUNE] "significance" | "fisher"
  int prune_at = 0;               // [PRUNE] 0=自動(densify終了時)。>0でそのiterに実行
};

static Args parse_args(int argc, char** argv) {
  Args a;
  auto need = [&](int& i) -> const char* {
    if (++i >= argc) { fprintf(stderr, "引数の値がありません\n"); exit(1); }
    return argv[i];
  };
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    if (k == "--images") a.images = need(i);
    else if (k == "--sparse") a.sparse = need(i);
    else if (k == "--out") a.out = need(i);
    else if (k == "--iters") a.iters = atoi(need(i));
    else if (k == "--downscale") a.downscale = atoi(need(i));
    else if (k == "--max_gaussians") a.max_gaussians = (size_t)atoll(need(i));
    else if (k == "--dump_renders") a.dump_renders = atoi(need(i));
    else if (k == "--seed") a.seed = (unsigned)atoi(need(i));
    else if (k == "--lambda_dssim") a.lambda_dssim = (float)atof(need(i));   // [DSSIM]
    else if (k == "--prune_keep") a.prune_keep = (float)atof(need(i));       // [PRUNE]
    else if (k == "--prune_score") a.prune_score = need(i);                  // [PRUNE]
    else if (k == "--prune_at") a.prune_at = atoi(need(i));                  // [PRUNE]
    else { fprintf(stderr, "未知の引数: %s\n", k.c_str()); exit(1); }
  }
  if (a.images.empty() || a.sparse.empty()) {
    fprintf(stderr,
      "usage: mini3dgs_train --images <ppm dir> --sparse <colmap sparse dir> "
      "--out out.ply [--iters N] [--downscale K] [--max_gaussians M] [--dump_renders K]\n");
    exit(1);
  }
  return a;
}

// ----------------------------------------------------------------
// 初期化: COLMAP点群 → ガウシアン
// スケールは近傍3点の平均距離 (空間ハッシュグリッドでNN検索)
// ----------------------------------------------------------------
static float inv_sigmoid(float x) { return logf(x / (1.f - x)); }

static void init_model(const colmap::Sparse& sp, HostModel& m) {
  const size_t N = sp.points.size();
  m.resize(N);

  // バウンディングボックスからグリッドセルサイズを決定
  float lo[3] = {1e30f,1e30f,1e30f}, hi[3] = {-1e30f,-1e30f,-1e30f};
  for (const auto& p : sp.points)
    for (int c = 0; c < 3; c++) {
      lo[c] = std::min(lo[c], p.xyz[c]);
      hi[c] = std::max(hi[c], p.xyz[c]);
    }
  const float diag = std::sqrt(
      (hi[0]-lo[0])*(hi[0]-lo[0]) + (hi[1]-lo[1])*(hi[1]-lo[1]) + (hi[2]-lo[2])*(hi[2]-lo[2]));
  const float cell = std::max(1e-6f, diag / 256.f);

  auto key_of = [&](const float* p) -> uint64_t {
    const int64_t gx = (int64_t)std::floor((p[0]-lo[0]) / cell);
    const int64_t gy = (int64_t)std::floor((p[1]-lo[1]) / cell);
    const int64_t gz = (int64_t)std::floor((p[2]-lo[2]) / cell);
    return ((uint64_t)(gx & 0x1FFFFF) << 42) | ((uint64_t)(gy & 0x1FFFFF) << 21) | (uint64_t)(gz & 0x1FFFFF);
  };
  std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
  grid.reserve(N);
  for (size_t i = 0; i < N; i++) grid[key_of(sp.points[i].xyz)].push_back((uint32_t)i);

  // 近傍3点の平均距離²を求める (見つからなければ探索半径を広げる)
  auto knn3_mean_dist = [&](size_t i) -> float {
    const float* p = sp.points[i].xyz;
    float best[3] = {1e30f, 1e30f, 1e30f};
    for (int ring = 1; ring <= 4; ring++) {
      const int64_t gx = (int64_t)std::floor((p[0]-lo[0]) / cell);
      const int64_t gy = (int64_t)std::floor((p[1]-lo[1]) / cell);
      const int64_t gz = (int64_t)std::floor((p[2]-lo[2]) / cell);
      for (int64_t dx = -ring; dx <= ring; dx++)
        for (int64_t dy = -ring; dy <= ring; dy++)
          for (int64_t dz = -ring; dz <= ring; dz++) {
            if (ring > 1 && std::max({std::abs(dx),std::abs(dy),std::abs(dz)}) < ring)
              continue; // 内側は探索済み
            const uint64_t k =
              ((uint64_t)((gx+dx) & 0x1FFFFF) << 42) |
              ((uint64_t)((gy+dy) & 0x1FFFFF) << 21) |
              (uint64_t)((gz+dz) & 0x1FFFFF);
            auto it = grid.find(k);
            if (it == grid.end()) continue;
            for (uint32_t j : it->second) {
              if (j == i) continue;
              const float* q = sp.points[j].xyz;
              const float d2 = (p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2]);
              if (d2 < best[0]) { best[2]=best[1]; best[1]=best[0]; best[0]=d2; }
              else if (d2 < best[1]) { best[2]=best[1]; best[1]=d2; }
              else if (d2 < best[2]) { best[2]=d2; }
            }
          }
      if (best[2] < 1e29f) break;  // 3点見つかった
    }
    float sum = 0; int cnt = 0;
    for (int k = 0; k < 3; k++) if (best[k] < 1e29f) { sum += std::sqrt(best[k]); cnt++; }
    return cnt ? sum / cnt : cell;
  };

  for (size_t i = 0; i < N; i++) {
    const auto& p = sp.points[i];
    for (int c = 0; c < 3; c++) m.pos[i*3+c] = p.xyz[c];
    const float d = std::max(1e-7f, knn3_mean_dist(i));
    const float ls = logf(d);
    for (int c = 0; c < 3; c++) m.log_scale[i*3+c] = ls;
    m.rot[i*4+0] = 1.f; m.rot[i*4+1] = m.rot[i*4+2] = m.rot[i*4+3] = 0.f;
    m.opacity[i] = inv_sigmoid(0.1f);
    for (int c = 0; c < 3; c++)
      m.f_dc[i*3+c] = ((float)p.rgb[c] / 255.f - 0.5f) / 0.28209479177387814f;
  }
}

// シーンサイズ: カメラ重心からの最大距離 × 1.1 (Inria方式)
static float compute_scene_extent(const std::vector<Camera>& cams) {
  float cen[3] = {0,0,0};
  std::vector<std::array<float,3>> centers;
  // カメラ中心 = -Rᵀ t
  for (const auto& c : cams) {
    std::array<float,3> p;
    for (int r = 0; r < 3; r++)
      p[r] = -(c.R[0*3+r]*c.t[0] + c.R[1*3+r]*c.t[1] + c.R[2*3+r]*c.t[2]);
    centers.push_back(p);
    for (int k = 0; k < 3; k++) cen[k] += p[k];
  }
  for (int k = 0; k < 3; k++) cen[k] /= (float)cams.size();
  float maxd = 0;
  for (const auto& p : centers) {
    const float d = std::sqrt((p[0]-cen[0])*(p[0]-cen[0]) +
                              (p[1]-cen[1])*(p[1]-cen[1]) +
                              (p[2]-cen[2])*(p[2]-cen[2]));
    maxd = std::max(maxd, d);
  }
  return std::max(maxd * 1.1f, 1e-3f);
}

// ----------------------------------------------------------------
// Densification (CPU側で再構成して再アップロード)
// ----------------------------------------------------------------
static void densify_and_prune(GpuTrainer& trainer, HostModel& m, std::mt19937& rng,
                              float scene_extent, size_t max_gaussians,
                              float grad_threshold, bool prune_big) {
  std::vector<float> grad_accum, max_radii;
  std::vector<int> denom;
  trainer.get_densify_stats(grad_accum, denom, max_radii);
  trainer.download(m);
  const size_t N = m.n;

  HostModel out;
  out.resize(0);
  auto reserve_all = [&](size_t cap) {
    out.pos.reserve(cap*3); out.log_scale.reserve(cap*3); out.rot.reserve(cap*4);
    out.opacity.reserve(cap); out.f_dc.reserve(cap*3);
    out.m_pos.reserve(cap*3); out.v_pos.reserve(cap*3);
    out.m_ls.reserve(cap*3); out.v_ls.reserve(cap*3);
    out.m_rot.reserve(cap*4); out.v_rot.reserve(cap*4);
    out.m_op.reserve(cap); out.v_op.reserve(cap);
    out.m_dc.reserve(cap*3); out.v_dc.reserve(cap*3);
  };
  reserve_all(N + N/4);

  std::normal_distribution<float> gauss(0.f, 1.f);
  size_t n_clone = 0, n_split = 0, n_prune = 0;

  // 既存パラメータをコピーする補助 (Adam状態込み, momはゼロ初期化オプション)
  auto push_from = [&](size_t i, const float* pos_override, const float* ls_override,
                       bool zero_moments) {
    for (int c = 0; c < 3; c++) {
      out.pos.push_back(pos_override ? pos_override[c] : m.pos[i*3+c]);
      out.log_scale.push_back(ls_override ? ls_override[c] : m.log_scale[i*3+c]);
      out.f_dc.push_back(m.f_dc[i*3+c]);
      out.m_pos.push_back(zero_moments ? 0.f : m.m_pos[i*3+c]);
      out.v_pos.push_back(zero_moments ? 0.f : m.v_pos[i*3+c]);
      out.m_ls.push_back(zero_moments ? 0.f : m.m_ls[i*3+c]);
      out.v_ls.push_back(zero_moments ? 0.f : m.v_ls[i*3+c]);
      out.m_dc.push_back(zero_moments ? 0.f : m.m_dc[i*3+c]);
      out.v_dc.push_back(zero_moments ? 0.f : m.v_dc[i*3+c]);
    }
    for (int c = 0; c < 4; c++) {
      out.rot.push_back(m.rot[i*4+c]);
      out.m_rot.push_back(zero_moments ? 0.f : m.m_rot[i*4+c]);
      out.v_rot.push_back(zero_moments ? 0.f : m.v_rot[i*4+c]);
    }
    out.opacity.push_back(m.opacity[i]);
    out.m_op.push_back(zero_moments ? 0.f : m.m_op[i]);
    out.v_op.push_back(zero_moments ? 0.f : m.v_op[i]);
    out.n++;
  };

  // 回転行列 (split時のサンプリング用)
  auto rot_mat = [&](size_t i, float R[9]) {
    float q[4] = { m.rot[i*4], m.rot[i*4+1], m.rot[i*4+2], m.rot[i*4+3] };
    float n = std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (n < 1e-12f) n = 1e-12f;
    const float w=q[0]/n, x=q[1]/n, y=q[2]/n, z=q[3]/n;
    R[0]=1-2*(y*y+z*z); R[1]=2*(x*y-w*z); R[2]=2*(x*z+w*y);
    R[3]=2*(x*y+w*z); R[4]=1-2*(x*x+z*z); R[5]=2*(y*z-w*x);
    R[6]=2*(x*z-w*y); R[7]=2*(y*z+w*x); R[8]=1-2*(x*x+y*y);
  };

  const bool can_grow = N < max_gaussians;
  for (size_t i = 0; i < N; i++) {
    const float opa = 1.f / (1.f + std::exp(-m.opacity[i]));
    const float smax = std::exp(std::max({m.log_scale[i*3], m.log_scale[i*3+1], m.log_scale[i*3+2]}));
    // プルーン
    if (opa < 0.005f || (prune_big && smax > 0.5f * scene_extent)) { n_prune++; continue; }

    const float avg_grad = denom[i] > 0 ? grad_accum[i] / (float)denom[i] : 0.f;
    if (can_grow && avg_grad > grad_threshold) {
      if (smax > 0.01f * scene_extent) {
        // split: 元のガウシアン分布から2点サンプル、スケール1/1.6
        float R[9]; rot_mat(i, R);
        float new_ls[3];
        for (int c = 0; c < 3; c++) new_ls[c] = m.log_scale[i*3+c] - logf(1.6f);
        for (int k = 0; k < 2; k++) {
          float local[3] = {
            gauss(rng) * std::exp(m.log_scale[i*3]),
            gauss(rng) * std::exp(m.log_scale[i*3+1]),
            gauss(rng) * std::exp(m.log_scale[i*3+2])
          };
          float new_pos[3];
          for (int r = 0; r < 3; r++)
            new_pos[r] = m.pos[i*3+r] + R[r*3]*local[0] + R[r*3+1]*local[1] + R[r*3+2]*local[2];
          push_from(i, new_pos, new_ls, true);
        }
        n_split++;
      } else {
        // clone: そのまま複製
        push_from(i, nullptr, nullptr, false);
        push_from(i, nullptr, nullptr, true);
        n_clone++;
      }
    } else {
      push_from(i, nullptr, nullptr, false);
    }
  }

  printf("  densify: %zu → %zu (clone %zu, split %zu, prune %zu)\n",
         N, out.n, n_clone, n_split, n_prune);
  m = std::move(out);
  trainer.upload(m);
}

// ----------------------------------------------------------------
// [PRUNE] 方針A: 感度スコアで一括枝刈り (生存側のAdam状態は保持)
//   fisher       : opacity^2 · Σ_view (dL/dopacity)^2   (OBD流の削除コスト推定)
//   significance : opacity   · Σ_view hits · vol^(1/3)  (LightGaussian流)
// ----------------------------------------------------------------
static void prune_by_score(GpuTrainer& trainer, HostModel& m,
                           const std::vector<Camera>& cams,
                           const std::vector<ppm::Image>& images,
                           float keep_ratio, bool use_fisher) {
  trainer.score_reset();
  for (size_t v = 0; v < cams.size(); v++)
    trainer.score_accumulate(cams[v], images[v].rgb.data(), use_fisher);
  std::vector<float> fisher; std::vector<int> hits;
  trainer.get_scores(fisher, hits);

  trainer.download(m);
  const size_t N = m.n;
  const int keep = std::max(1, (int)std::lround((double)N * keep_ratio));

  std::vector<float> score(N);
  for (size_t i = 0; i < N; i++) {
    const float opa = 1.f / (1.f + std::exp(-m.opacity[i]));
    if (use_fisher) {
      score[i] = opa * opa * fisher[i];
    } else {
      const float vol = std::exp(m.log_scale[i*3]) * std::exp(m.log_scale[i*3+1])
                      * std::exp(m.log_scale[i*3+2]);
      score[i] = opa * (float)hits[i] * std::cbrt(std::max(vol, 1e-12f));
    }
  }

  std::vector<int> idx(N); std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin()+keep, idx.end(),
                    [&](int a, int b){ return score[a] > score[b]; });
  idx.resize(keep);
  std::sort(idx.begin(), idx.end());

  HostModel out; out.resize(0);
  auto keep_one = [&](size_t i){
    for (int c=0;c<3;c++){
      out.pos.push_back(m.pos[i*3+c]); out.log_scale.push_back(m.log_scale[i*3+c]);
      out.f_dc.push_back(m.f_dc[i*3+c]);
      out.m_pos.push_back(m.m_pos[i*3+c]); out.v_pos.push_back(m.v_pos[i*3+c]);
      out.m_ls.push_back(m.m_ls[i*3+c]);   out.v_ls.push_back(m.v_ls[i*3+c]);
      out.m_dc.push_back(m.m_dc[i*3+c]);   out.v_dc.push_back(m.v_dc[i*3+c]);
    }
    for (int c=0;c<4;c++){
      out.rot.push_back(m.rot[i*4+c]);
      out.m_rot.push_back(m.m_rot[i*4+c]); out.v_rot.push_back(m.v_rot[i*4+c]);
    }
    out.opacity.push_back(m.opacity[i]);
    out.m_op.push_back(m.m_op[i]); out.v_op.push_back(m.v_op[i]);
    out.n++;
  };
  for (int j : idx) keep_one((size_t)j);

  printf("  prune(%s): %zu → %zu (keep %.0f%%)\n",
         use_fisher ? "fisher" : "significance", N, out.n, keep_ratio*100.f);
  m = std::move(out);
  trainer.upload(m);
}

// ----------------------------------------------------------------
// 3DGS標準PLY保存 (ビューワー互換)
// ----------------------------------------------------------------
static void save_ply(const std::string& path, const HostModel& m) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { fprintf(stderr, "書き込めません: %s\n", path.c_str()); exit(1); }
  fprintf(f,
    "ply\nformat binary_little_endian 1.0\n"
    "element vertex %zu\n"
    "property float x\nproperty float y\nproperty float z\n"
    "property float nx\nproperty float ny\nproperty float nz\n"
    "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
    "property float opacity\n"
    "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
    "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
    "end_header\n", m.n);
  std::vector<float> row(17);
  for (size_t i = 0; i < m.n; i++) {
    row[0] = m.pos[i*3]; row[1] = m.pos[i*3+1]; row[2] = m.pos[i*3+2];
    row[3] = row[4] = row[5] = 0.f;  // 法線(未使用)
    row[6] = m.f_dc[i*3]; row[7] = m.f_dc[i*3+1]; row[8] = m.f_dc[i*3+2];
    row[9] = m.opacity[i];           // ロジットのまま (標準形式)
    row[10] = m.log_scale[i*3]; row[11] = m.log_scale[i*3+1]; row[12] = m.log_scale[i*3+2];
    row[13] = m.rot[i*4]; row[14] = m.rot[i*4+1]; row[15] = m.rot[i*4+2]; row[16] = m.rot[i*4+3];
    fwrite(row.data(), 4, 17, f);
  }
  fclose(f);
  printf("保存: %s (%zu gaussians)\n", path.c_str(), m.n);
}

// ----------------------------------------------------------------
// main
// ----------------------------------------------------------------
int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);

  // 1. COLMAP読み込み
  printf("COLMAP sparse読み込み: %s\n", args.sparse.c_str());
  colmap::Sparse sparse = colmap::load_sparse(args.sparse);
  printf("  カメラ %zu / 3D点 %zu\n", sparse.cameras.size(), sparse.points.size());
  if (sparse.cameras.empty() || sparse.points.empty()) {
    fprintf(stderr, "カメラまたは点群が空です\n");
    return 1;
  }

  // 2. 画像読み込み (.ppm; COLMAPの画像名の拡張子を差し替えて探す)
  printf("画像読み込み: %s (downscale %d)\n", args.images.c_str(), args.downscale);
  std::vector<ppm::Image> images;
  std::vector<Camera> cams;
  for (auto& cam : sparse.cameras) {
    std::string base = cam.name;
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    const std::string path = args.images + "/" + base + ".ppm";
    ppm::Image img;
    try {
      img = ppm::load(path);
    } catch (const std::exception& e) {
      fprintf(stderr, "  スキップ (%s)\n", e.what());
      continue;
    }
    if (img.width != cam.width || img.height != cam.height) {
      fprintf(stderr, "  警告: %s のサイズ(%dx%d)がCOLMAP登録(%dx%d)と不一致。スキップ\n",
              path.c_str(), img.width, img.height, cam.width, cam.height);
      continue;
    }
    img = ppm::downscale(img, args.downscale);
    Camera c = cam;
    const float s = 1.f / (float)args.downscale;
    c.width = img.width; c.height = img.height;
    c.fx *= s; c.fy *= s; c.cx *= s; c.cy *= s;
    cams.push_back(c);
    images.push_back(std::move(img));
  }
  printf("  使用画像 %zu枚\n", images.size());
  if (images.empty()) {
    fprintf(stderr, "学習に使える画像がありません (prepare.shでPPMを生成しましたか?)\n");
    return 1;
  }

  // 3. 初期化
  HostModel model;
  init_model(sparse, model);
  TrainConfig cfg;
  cfg.iterations = args.iters;
  cfg.scene_extent = compute_scene_extent(cams);
  cfg.lambda_dssim = args.lambda_dssim;   // [DSSIM]
  printf("scene_extent = %.3f, 初期ガウシアン %zu, λ_dssim=%.2f\n",
         cfg.scene_extent, model.n, cfg.lambda_dssim);

  GpuTrainer trainer;
  trainer.upload(model);

  // 4. 学習
  std::mt19937 rng(args.seed);
  std::vector<int> order(cams.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
  std::shuffle(order.begin(), order.end(), rng);
  size_t order_pos = 0;

  const int densify_from = 500;
  const int densify_until = args.iters / 2;
  const int densify_interval = 100;
  const int opacity_reset_interval = 3000;
  const float grad_threshold = 0.0002f;
  // [PRUNE] 実行iter (0=自動: densify終了直後)。以降が fine-tune 期間になる
  const int prune_at = (args.prune_at > 0) ? args.prune_at : densify_until;
  const bool prune_use_fisher = (args.prune_score == "fisher");
  bool pruned_done = false;

  double loss_ema = -1;
  const auto t0 = std::chrono::steady_clock::now();

  for (int iter = 0; iter < args.iters; iter++) {
    if (order_pos >= order.size()) {
      std::shuffle(order.begin(), order.end(), rng);
      order_pos = 0;
    }
    const int ci = order[order_pos++];
    const bool collect = (iter >= densify_from && iter < densify_until);
    const float loss = trainer.step(cams[ci], images[ci].rgb.data(), iter, cfg, collect);
    if (loss >= 0)
      loss_ema = loss_ema < 0 ? loss : loss_ema * 0.99 + loss * 0.01;

    if (collect && (iter + 1) % densify_interval == 0) {
      densify_and_prune(trainer, model, rng, cfg.scene_extent, args.max_gaussians,
                        grad_threshold, iter > opacity_reset_interval);
      trainer.reset_densify_stats();
    }
    if (iter > 0 && iter % opacity_reset_interval == 0 && iter < densify_until) {
      printf("  opacity reset (iter %d)\n", iter);
      trainer.clamp_opacity(0.01f);
    }
    // [PRUNE] 一括枝刈り (1回のみ)。以降の iters が fine-tune になる
    if (!pruned_done && args.prune_keep > 0.f && args.prune_keep < 1.f && iter == prune_at) {
      prune_by_score(trainer, model, cams, images, args.prune_keep, prune_use_fisher);
      pruned_done = true;
    }
    if ((iter + 1) % 200 == 0) {
      const auto t1 = std::chrono::steady_clock::now();
      const double sec = std::chrono::duration<double>(t1 - t0).count();
      printf("iter %5d/%d  L1(ema)=%.5f  N=%zu  %.1f it/s\n",
             iter + 1, args.iters, loss_ema, trainer.num_gaussians(),
             (iter + 1) / sec);
      fflush(stdout);
    }
    if (args.dump_renders > 0 && (iter + 1) % args.dump_renders == 0) {
      std::vector<uint8_t> img;
      trainer.render(cams[0], img);
      char path[256];
      snprintf(path, sizeof(path), "render_%05d.ppm", iter + 1);
      ppm::save(path, cams[0].width, cams[0].height, img.data());
    }
  }

  // 5. 保存
  trainer.download(model);
  save_ply(args.out, model);
  return 0;
}
