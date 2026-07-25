// cpu_ref.h — test_train_cpu.cpp から検証済みCPU参照(レンダラ/学習/Adam)を抽出
#pragma once
#include "gs_math.h"
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cmath>
#include <cstdint>

struct Cam {
  int W, H;
  float fx, fy, cx, cy;
  float R[9], t[3];   // world→camera (行優先)
  float tanx, tany;
};

struct Model {
  int n;
  std::vector<float> pos, ls, rot, op, dc;            // パラメータ
  std::vector<float> g_pos, g_ls, g_rot, g_op, g_dc;  // 勾配
  std::vector<float> m_, v_;                          // Adam (全パラメータ連結)
  void init(int N) {
    n = N;
    pos.assign(3*N, 0); ls.assign(3*N, 0); rot.assign(4*N, 0);
    op.assign(N, 0); dc.assign(3*N, 0);
    g_pos.assign(3*N, 0); g_ls.assign(3*N, 0); g_rot.assign(4*N, 0);
    g_op.assign(N, 0); g_dc.assign(3*N, 0);
    m_.assign(14*N, 0); v_.assign(14*N, 0);
  }
  void zero_grad() {
    std::fill(g_pos.begin(), g_pos.end(), 0.f);
    std::fill(g_ls.begin(), g_ls.end(), 0.f);
    std::fill(g_rot.begin(), g_rot.end(), 0.f);
    std::fill(g_op.begin(), g_op.end(), 0.f);
    std::fill(g_dc.begin(), g_dc.end(), 0.f);
  }
};

// 前処理結果 (rasterizer.cu preprocess_kernel と同一)
struct Pre {
  std::vector<float> mean2d;   // 2n
  std::vector<float> conic;    // 3n
  std::vector<float> opa, depth; // n
  std::vector<float> col;      // 3n
  std::vector<int>   radius;   // n (0=カリング)
  std::vector<int>   order;    // 深度昇順
};

static void preprocess(const Model& md, const Cam& cam, Pre& pre) {
  const int n = md.n;
  pre.mean2d.assign(2*n, 0); pre.conic.assign(3*n, 0);
  pre.opa.assign(n, 0); pre.depth.assign(n, 0);
  pre.col.assign(3*n, 0); pre.radius.assign(n, 0);
  for (int i = 0; i < n; i++) {
    const float* p = &md.pos[i*3];
    float t[3];
    for (int r = 0; r < 3; r++)
      t[r] = cam.R[r*3]*p[0] + cam.R[r*3+1]*p[1] + cam.R[r*3+2]*p[2] + cam.t[r];
    if (t[2] < 0.2f) continue;
    float qn[4], nrm;
    gs::quat_normalize(&md.rot[i*4], qn, &nrm);
    float cov6[6];
    gs::compute_cov3d(&md.ls[i*3], qn, cov6);
    float abc[3];
    gs::compute_cov2d(cov6, cam.R, t, cam.fx, cam.fy, cam.tanx, cam.tany, abc);
    float conic[3];
    if (!gs::compute_conic(abc, conic)) continue;
    const float mid = 0.5f * (abc[0] + abc[2]);
    const float det = abc[0]*abc[2] - abc[1]*abc[1];
    const float rad = std::sqrt(std::max(0.1f, mid*mid - det));
    const int radius = (int)std::ceil(3.f * std::sqrt(mid + rad));
    float m2[2];
    gs::project_mean(t, cam.fx, cam.fy, cam.cx, cam.cy, m2);
    if (m2[0] + radius < 0 || m2[0] - radius >= cam.W ||
        m2[1] + radius < 0 || m2[1] - radius >= cam.H) continue;
    pre.mean2d[i*2] = m2[0]; pre.mean2d[i*2+1] = m2[1];
    pre.conic[i*3] = conic[0]; pre.conic[i*3+1] = conic[1]; pre.conic[i*3+2] = conic[2];
    pre.opa[i] = gs::sigmoidf(md.op[i]);
    pre.depth[i] = t[2];
    for (int c = 0; c < 3; c++)
      pre.col[i*3+c] = std::max(0.f, 0.5f + gs::SH_C0 * md.dc[i*3+c]);
    pre.radius[i] = radius;
  }
  pre.order.resize(n);
  std::iota(pre.order.begin(), pre.order.end(), 0);
  std::sort(pre.order.begin(), pre.order.end(),
            [&](int a, int b){ return pre.depth[a] < pre.depth[b]; });
}

// forwardのみ (GT生成・PSNR評価用)。out: W*H*3 float
static void render(const Model& md, const Cam& cam, std::vector<float>& out) {
  Pre pre;
  preprocess(md, cam, pre);
  out.assign((size_t)cam.W*cam.H*3, 0.f);
  for (int py = 0; py < cam.H; py++)
    for (int px = 0; px < cam.W; px++) {
      const float fpx = px + 0.5f, fpy = py + 0.5f;
      float T = 1.f, C[3] = {0,0,0};
      for (int oi : pre.order) {
        if (pre.radius[oi] <= 0) continue;
        const float dx = fpx - pre.mean2d[oi*2], dy = fpy - pre.mean2d[oi*2+1];
        if (std::fabs(dx) > pre.radius[oi] || std::fabs(dy) > pre.radius[oi]) continue;
        const float* co = &pre.conic[oi*3];
        const float power = -0.5f*(co[0]*dx*dx + co[2]*dy*dy) - co[1]*dx*dy;
        if (power > 0.f) continue;
        float alpha = pre.opa[oi] * std::exp(power);
        if (alpha > 0.99f) alpha = 0.99f;
        if (alpha < 1.f/255.f) continue;
        const float testT = T * (1.f - alpha);
        if (testT < 1e-4f) break;
        for (int c = 0; c < 3; c++) C[c] += pre.col[oi*3+c] * alpha * T;
        T = testT;
      }
      for (int c = 0; c < 3; c++) out[((size_t)py*cam.W+px)*3+c] = C[c];
    }
}

// 1イテレーション: forward + L1 loss + backward (rasterizer.cuと同一の式)。lossを返す
static float train_step(Model& md, const Cam& cam, const std::vector<uint8_t>& gt) {
  Pre pre;
  preprocess(md, cam, pre);
  const int n = md.n;
  // ピクセル空間勾配の累積バッファ
  std::vector<float> dmean2d(2*n, 0), dconic(3*n, 0), dopa(n, 0), drgb(3*n, 0);
  const float invN = 1.f / (float)(cam.W * cam.H * 3);
  double loss = 0;

  struct Contrib { int id; float alpha, G, dx, dy; };
  std::vector<Contrib> list;
  list.reserve(256);

  for (int py = 0; py < cam.H; py++)
    for (int px = 0; px < cam.W; px++) {
      const float fpx = px + 0.5f, fpy = py + 0.5f;
      // --- forward (寄与リストを記録) ---
      float T = 1.f, C[3] = {0,0,0};
      list.clear();
      for (int oi : pre.order) {
        if (pre.radius[oi] <= 0) continue;
        const float dx = fpx - pre.mean2d[oi*2], dy = fpy - pre.mean2d[oi*2+1];
        if (std::fabs(dx) > pre.radius[oi] || std::fabs(dy) > pre.radius[oi]) continue;
        const float* co = &pre.conic[oi*3];
        const float power = -0.5f*(co[0]*dx*dx + co[2]*dy*dy) - co[1]*dx*dy;
        if (power > 0.f) continue;
        const float G = std::exp(power);
        float alpha = pre.opa[oi] * G;
        if (alpha > 0.99f) alpha = 0.99f;
        if (alpha < 1.f/255.f) continue;
        const float testT = T * (1.f - alpha);
        if (testT < 1e-4f) break;
        for (int c = 0; c < 3; c++) C[c] += pre.col[oi*3+c] * alpha * T;
        T = testT;
        list.push_back({oi, alpha, G, dx, dy});
      }
      // --- L1 loss & dL/dpixel (loss_grad_kernelと同一) ---
      const size_t pix = (size_t)py*cam.W + px;
      float dLp[3];
      for (int c = 0; c < 3; c++) {
        const float diff = C[c] - (float)gt[pix*3+c] / 255.f;
        dLp[c] = (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) * invN;
        loss += std::fabs(diff) * invN;
      }
      // --- backward (render_backward_kernelと同一の後→前走査) ---
      float accum[3] = {0,0,0}, last_alpha = 0.f, last_color[3] = {0,0,0};
      for (int k = (int)list.size() - 1; k >= 0; k--) {
        const Contrib& cb = list[k];
        T = T / (1.f - cb.alpha);
        const float* col = &pre.col[cb.id*3];
        float dL_dalpha = 0.f;
        for (int c = 0; c < 3; c++) {
          drgb[cb.id*3+c] += cb.alpha * T * dLp[c];
          accum[c] = last_alpha * last_color[c] + (1.f - last_alpha) * accum[c];
          dL_dalpha += (col[c] - accum[c]) * dLp[c];
        }
        dL_dalpha *= T;
        last_alpha = cb.alpha;
        for (int c = 0; c < 3; c++) last_color[c] = col[c];
        dopa[cb.id] += dL_dalpha * cb.G;
        const float dpower = dL_dalpha * pre.opa[cb.id] * cb.G;
        const float* co = &pre.conic[cb.id*3];
        dconic[cb.id*3]   += dpower * (-0.5f * cb.dx * cb.dx);
        dconic[cb.id*3+1] += dpower * (-cb.dx * cb.dy);
        dconic[cb.id*3+2] += dpower * (-0.5f * cb.dy * cb.dy);
        const float ddx = dpower * (-(co[0]*cb.dx + co[1]*cb.dy));
        const float ddy = dpower * (-(co[2]*cb.dy + co[1]*cb.dx));
        dmean2d[cb.id*2]   += -ddx;
        dmean2d[cb.id*2+1] += -ddy;
      }
    }

  // --- preprocess backward (preprocess_backward_kernelと同一チェーン) ---
  md.zero_grad();
  for (int i = 0; i < n; i++) {
    if (pre.radius[i] <= 0) continue;
    const float* p = &md.pos[i*3];
    float t[3];
    for (int r = 0; r < 3; r++)
      t[r] = cam.R[r*3]*p[0] + cam.R[r*3+1]*p[1] + cam.R[r*3+2]*p[2] + cam.t[r];
    float qn[4], nrm;
    gs::quat_normalize(&md.rot[i*4], qn, &nrm);
    float cov6[6];
    gs::compute_cov3d(&md.ls[i*3], qn, cov6);
    float abc[3];
    gs::compute_cov2d(cov6, cam.R, t, cam.fx, cam.fy, cam.tanx, cam.tany, abc);

    const float dconic3[3] = { dconic[i*3], dconic[i*3+1], dconic[i*3+2] };
    float dabc[3];
    gs::conic_backward(abc, dconic3, dabc);
    float dcov6[6], dt[3];
    gs::cov2d_backward(cov6, cam.R, t, cam.fx, cam.fy, cam.tanx, cam.tany, dabc, dcov6, dt);
    float dls[3], dqn[4], dqraw[4];
    gs::cov3d_backward(&md.ls[i*3], qn, dcov6, dls, dqn);
    gs::quat_normalize_backward(qn, nrm, dqn, dqraw);
    const float dm2a[2] = { dmean2d[i*2], dmean2d[i*2+1] };
    float dt_m[3];
    gs::project_mean_backward(t, cam.fx, cam.fy, dm2a, dt_m);
    dt[0] += dt_m[0]; dt[1] += dt_m[1]; dt[2] += dt_m[2];
    for (int c = 0; c < 3; c++)
      md.g_pos[i*3+c] = cam.R[0*3+c]*dt[0] + cam.R[1*3+c]*dt[1] + cam.R[2*3+c]*dt[2];
    for (int c = 0; c < 3; c++) md.g_ls[i*3+c] = dls[c];
    for (int c = 0; c < 4; c++) md.g_rot[i*4+c] = dqraw[c];
    const float o = gs::sigmoidf(md.op[i]);
    md.g_op[i] = dopa[i] * o * (1.f - o);
    for (int c = 0; c < 3; c++) {
      const float prec = 0.5f + gs::SH_C0 * md.dc[i*3+c];
      md.g_dc[i*3+c] = (prec > 0.f) ? gs::SH_C0 * drgb[i*3+c] : 0.f;
    }
  }
  return (float)loss;
}

// Adam (adam_kernelと同一: bias correction, eps=1e-15)
static void adam(std::vector<float>& param, const std::vector<float>& grad,
                 float* m, float* v, float lr, int iter) {
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
  const float bc1 = 1.f - std::pow(b1, (float)iter);
  const float bc2 = 1.f - std::pow(b2, (float)iter);
  for (size_t i = 0; i < param.size(); i++) {
    const float g = grad[i];
    m[i] = b1*m[i] + (1.f-b1)*g;
    v[i] = b2*v[i] + (1.f-b2)*g*g;
    param[i] -= lr * (m[i]/bc1) / (std::sqrt(v[i]/bc2) + eps);
  }
}

static Cam make_cam(float azim, float elev, float dist, int W, int H, float f) {
  Cam cam; cam.W = W; cam.H = H;
  cam.fx = cam.fy = f; cam.cx = W*0.5f; cam.cy = H*0.5f;
  cam.tanx = W*0.5f/f; cam.tany = H*0.5f/f;
  const float eye[3] = { dist*std::cos(elev)*std::sin(azim),
                         dist*std::sin(elev),
                         dist*std::cos(elev)*std::cos(azim) };
  // forward = 原点方向 (カメラ+z), 標準CV系 (y下)
  float f3[3] = { -eye[0], -eye[1], -eye[2] };
  float fn = std::sqrt(f3[0]*f3[0]+f3[1]*f3[1]+f3[2]*f3[2]);
  for (int i=0;i<3;i++) f3[i]/=fn;
  const float upw[3] = {0,1,0};
  float r3[3] = { f3[1]*upw[2]-f3[2]*upw[1], f3[2]*upw[0]-f3[0]*upw[2], f3[0]*upw[1]-f3[1]*upw[0] };
  float rn = std::sqrt(r3[0]*r3[0]+r3[1]*r3[1]+r3[2]*r3[2]);
  for (int i=0;i<3;i++) r3[i]/=rn;
  float u3[3] = { f3[1]*r3[2]-f3[2]*r3[1], f3[2]*r3[0]-f3[0]*r3[2], f3[0]*r3[1]-f3[1]*r3[0] };
  for (int c=0;c<3;c++){ cam.R[c]=r3[c]; cam.R[3+c]=u3[c]; cam.R[6+c]=f3[c]; }
  for (int r=0;r<3;r++)
    cam.t[r] = -(cam.R[r*3]*eye[0] + cam.R[r*3+1]*eye[1] + cam.R[r*3+2]*eye[2]);
  return cam;
}

