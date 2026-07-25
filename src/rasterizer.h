// rasterizer.h — CUDAトレーナーの公開API (CUDA型を含まない)
#pragma once
#include <cstdint>
#include <vector>
#include <string>

struct Camera {
  int width = 0, height = 0;
  float fx = 0, fy = 0, cx = 0, cy = 0;
  float R[9];   // world→camera 回転 (行優先)
  float t[3];   // world→camera 並進
  std::string name;
};

// ホスト側モデル (SoA)。Adamモーメントも含む (densify時の往復用)
struct HostModel {
  size_t n = 0;
  std::vector<float> pos;        // 3n
  std::vector<float> log_scale;  // 3n
  std::vector<float> rot;        // 4n (生クォータニオン w,x,y,z)
  std::vector<float> opacity;    // n  (ロジット)
  std::vector<float> f_dc;       // 3n (SH DC係数)
  // Adam状態 (空なら0初期化される)
  std::vector<float> m_pos, v_pos, m_ls, v_ls, m_rot, v_rot, m_op, v_op, m_dc, v_dc;
  void resize(size_t N);
};

struct TrainConfig {
  int   iterations      = 7000;
  float lr_pos_init     = 1.6e-4f;  // ×scene_extent, 指数減衰
  float lr_pos_final    = 1.6e-6f;  // ×scene_extent
  float lr_scale        = 5e-3f;
  float lr_rot          = 1e-3f;
  float lr_opacity      = 5e-2f;
  float lr_dc           = 2.5e-3f;
  float scene_extent    = 1.f;
  float lambda_dssim    = 0.2f;      // [DSSIM] L = (1-λ)L1 + λ(1-SSIM)。0で無効
};

class GpuTrainer {
public:
  GpuTrainer();
  ~GpuTrainer();
  void upload(const HostModel& m);
  void download(HostModel& m);

  // 1イテレーション: forward → loss(L1) → backward → Adam。lossを返す。
  // gt_rgb: H*W*3 interleaved uint8
  float step(const Camera& cam, const uint8_t* gt_rgb, int iter,
             const TrainConfig& cfg, bool collect_densify_stats);

  // 学習なしのレンダリング (デバッグ出力用)。out_rgb: H*W*3 uint8
  void render(const Camera& cam, std::vector<uint8_t>& out_rgb);

  // densify統計 (mean2dのNDCスケール勾配ノルム累積 / 観測回数 / 最大半径px)
  void get_densify_stats(std::vector<float>& grad_accum,
                         std::vector<int>& denom,
                         std::vector<float>& max_radii);
  void reset_densify_stats();

  // 不透明度リセット: logit ≤ logit(0.01) にクランプ
  void clamp_opacity(float max_opacity);

  // [PRUNE] 枝刈りスコア算出 (方針A)
  //   score_reset() → 各学習視点で score_accumulate() → get_scores()
  //   fisher=true : Fisher感度 Σ_view (dL/dopacity)^2 を fisher_acc に積算
  //   fisher=false: significance 用に hits (塗った画素数) を積算
  void score_reset();
  void score_accumulate(const Camera& cam, const uint8_t* gt_rgb, bool fisher);
  void get_scores(std::vector<float>& fisher_acc, std::vector<int>& hits);

  size_t num_gaussians() const { return n_; }

private:
  struct Impl;
  Impl* impl_ = nullptr;
  size_t n_ = 0;
};
