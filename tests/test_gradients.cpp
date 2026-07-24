// test_gradients.cpp — gs_math.h の解析的勾配を数値微分(中心差分)と照合する。
// ラスタライザのαブレンディング逆伝播アルゴリズムもCPUで再現して検証する。
// build: g++ -O2 -std=c++17 -I../src test_gradients.cpp -o test_gradients
#include "../src/gs_math.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

static std::mt19937 rng(42);
static float urand(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(rng);
}

static int g_fail = 0;
static void check(const char* name, double analytic, double numeric) {
  double denom = std::max(1e-4, std::max(std::fabs(analytic), std::fabs(numeric)));
  double rel = std::fabs(analytic - numeric) / denom;
  bool ok = rel < 2e-2; // float精度+中心差分なので2%許容
  if (!ok) {
    printf("  FAIL %-22s analytic=%+.6e numeric=%+.6e rel=%.3e\n", name, analytic, numeric, rel);
    g_fail++;
  }
}

// ============================================================
// テスト1: パラメータ → cov2d(a,b,c) → conic の全チェーン + mean2d
// loss = Σ w_i * conic_i + Σ v_i * mean2d_i  (ランダム重み)
// 入力: pos(3), log_scale(3), q_raw(4)
// ============================================================
struct Scene {
  float W[9], tvec[3];     // world→cam
  float fx, fy, cx, cy, tanx, tany;
  float wconic[3], wmean[2]; // 損失重み
};

static double forward_loss(const Scene& sc, const float pos[3],
                           const float ls[3], const float qraw[4]) {
  float t[3];
  for (int r = 0; r < 3; r++)
    t[r] = sc.W[r*3]*pos[0] + sc.W[r*3+1]*pos[1] + sc.W[r*3+2]*pos[2] + sc.tvec[r];
  float qn[4], nrm;
  gs::quat_normalize(qraw, qn, &nrm);
  float cov6[6];
  gs::compute_cov3d(ls, qn, cov6);
  float abc[3];
  gs::compute_cov2d(cov6, sc.W, t, sc.fx, sc.fy, sc.tanx, sc.tany, abc);
  float conic[3];
  if (!gs::compute_conic(abc, conic)) { printf("conic degenerate\n"); exit(1); }
  float m2[2];
  gs::project_mean(t, sc.fx, sc.fy, sc.cx, sc.cy, m2);
  double L = 0;
  for (int i = 0; i < 3; i++) L += (double)sc.wconic[i] * conic[i];
  for (int i = 0; i < 2; i++) L += (double)sc.wmean[i] * m2[i];
  return L;
}

static void test_chain() {
  printf("[1] 共分散チェーン (pos, log_scale, quat → conic & mean2d)\n");
  for (int trial = 0; trial < 8; trial++) {
    Scene sc;
    // ランダムなworld→cam回転 (クォータニオンから)
    float qc[4] = { urand(-1,1), urand(-1,1), urand(-1,1), urand(-1,1) };
    float qcn[4]; gs::quat_normalize(qc, qcn, nullptr);
    gs::quat_to_R(qcn, sc.W);
    sc.tvec[0] = urand(-0.5f, 0.5f);
    sc.tvec[1] = urand(-0.5f, 0.5f);
    sc.tvec[2] = urand(3.f, 6.f);   // カメラ前方に来るよう調整
    sc.fx = urand(400, 800); sc.fy = urand(400, 800);
    sc.cx = 320; sc.cy = 240;
    sc.tanx = 0.7f; sc.tany = 0.5f;
    for (int i = 0; i < 3; i++) sc.wconic[i] = urand(-1, 1);
    for (int i = 0; i < 2; i++) sc.wmean[i] = urand(-1, 1) * 0.01f;

    float pos[3] = { urand(-0.5f,0.5f), urand(-0.5f,0.5f), urand(-0.5f,0.5f) };
    float ls[3] = { urand(-3.5f,-1.5f), urand(-3.5f,-1.5f), urand(-3.5f,-1.5f) };
    float qraw[4] = { urand(-1,1), urand(-1,1), urand(-1,1), urand(-1,1) };

    // ---- 解析的勾配 (カーネルと同じ手順) ----
    float t[3];
    for (int r = 0; r < 3; r++)
      t[r] = sc.W[r*3]*pos[0] + sc.W[r*3+1]*pos[1] + sc.W[r*3+2]*pos[2] + sc.tvec[r];
    float qn[4], nrm;
    gs::quat_normalize(qraw, qn, &nrm);
    float cov6[6];
    gs::compute_cov3d(ls, qn, cov6);
    float abc[3];
    gs::compute_cov2d(cov6, sc.W, t, sc.fx, sc.fy, sc.tanx, sc.tany, abc);

    float dconic[3] = { sc.wconic[0], sc.wconic[1], sc.wconic[2] };
    float dabc[3];
    gs::conic_backward(abc, dconic, dabc);
    float dcov6[6], dt_cov[3];
    gs::cov2d_backward(cov6, sc.W, t, sc.fx, sc.fy, sc.tanx, sc.tany, dabc, dcov6, dt_cov);
    float dls[3], dqn[4];
    gs::cov3d_backward(ls, qn, dcov6, dls, dqn);
    float dqraw[4];
    gs::quat_normalize_backward(qn, nrm, dqn, dqraw);
    float dmean2d[2] = { sc.wmean[0], sc.wmean[1] };
    float dt_mean[3];
    gs::project_mean_backward(t, sc.fx, sc.fy, dmean2d, dt_mean);
    float dt[3] = { dt_cov[0]+dt_mean[0], dt_cov[1]+dt_mean[1], dt_cov[2]+dt_mean[2] };
    float dpos[3];
    for (int c = 0; c < 3; c++)
      dpos[c] = sc.W[0*3+c]*dt[0] + sc.W[1*3+c]*dt[1] + sc.W[2*3+c]*dt[2]; // Wᵀ dt

    // ---- 数値微分 ----
    const double EPS = 1e-3;
    auto fd = [&](float* arr, int i) {
      float orig = arr[i];
      arr[i] = orig + (float)EPS; double Lp = forward_loss(sc, pos, ls, qraw);
      arr[i] = orig - (float)EPS; double Lm = forward_loss(sc, pos, ls, qraw);
      arr[i] = orig;
      return (Lp - Lm) / (2*EPS);
    };
    char name[64];
    for (int i = 0; i < 3; i++) {
      snprintf(name, 64, "t%d dpos[%d]", trial, i);
      check(name, dpos[i], fd(pos, i));
    }
    for (int i = 0; i < 3; i++) {
      snprintf(name, 64, "t%d dlog_scale[%d]", trial, i);
      check(name, dls[i], fd(ls, i));
    }
    for (int i = 0; i < 4; i++) {
      snprintf(name, 64, "t%d dqraw[%d]", trial, i);
      check(name, dqraw[i], fd(qraw, i));
    }
  }
  printf("  done\n");
}

// ============================================================
// テスト2: αブレンディングの逆伝播
// (カーネルに実装するreverse-accumulationアルゴリズムをCPUで再現しFD照合)
// ============================================================
template <typename F>
struct GauT {
  F mean[2], conic[3], opa, rgb[3];
};
using Gau = GauT<double>;   // ブレンドテストはdouble精度で実行 (FDの桁落ち回避)

// forward: 1ピクセルの前→後ブレンド。寄与数と最終Tも返す (カーネルと同一ロジック)
static void blend_forward(const std::vector<Gau>& gs_, double px, double py,
                          double C[3], double* T_final, int* n_contrib) {
  double T = 1.0;
  C[0] = C[1] = C[2] = 0.f;
  int last = 0;
  for (int i = 0; i < (int)gs_.size(); i++) {
    const Gau& g = gs_[i];
    const double dx = px - g.mean[0], dy = py - g.mean[1];
    const double power = -0.5*(g.conic[0]*dx*dx + g.conic[2]*dy*dy) - g.conic[1]*dx*dy;
    if (power > 0.0) continue;
    double alpha = g.opa * exp(power);
    if (alpha > 0.99) alpha = 0.99;
    if (alpha < 1.0/255.0) continue;
    const double testT = T * (1.0 - alpha);
    if (testT < 1e-4) break;
    for (int c = 0; c < 3; c++) C[c] += g.rgb[c] * alpha * T;
    T = testT;
    last = i + 1;
  }
  *T_final = T;
  *n_contrib = last;
}

// backward: 後→前に走査し勾配を求める (カーネルと同一アルゴリズム)
static void blend_backward(const std::vector<Gau>& gs_, double px, double py,
                           double T_final, int n_contrib, const double dL_dC[3],
                           std::vector<Gau>& grad /* 同形状, 勾配格納 */) {
  double T = T_final;
  double accum[3] = {0,0,0};
  double last_alpha = 0.0, last_color[3] = {0,0,0};
  for (int i = n_contrib - 1; i >= 0; i--) {
    const Gau& g = gs_[i];
    const double dx = px - g.mean[0], dy = py - g.mean[1];
    const double power = -0.5*(g.conic[0]*dx*dx + g.conic[2]*dy*dy) - g.conic[1]*dx*dy;
    if (power > 0.0) continue;
    const double G = exp(power);
    double alpha = g.opa * G;
    if (alpha > 0.99) alpha = 0.99;
    if (alpha < 1.0/255.0) continue;
    T = T / (1.0 - alpha);
    // 色勾配
    for (int c = 0; c < 3; c++) grad[i].rgb[c] += alpha * T * dL_dC[c];
    // α勾配 (この後ろに積もった色 accum を差し引く)
    double dL_dalpha = 0.0;
    for (int c = 0; c < 3; c++) {
      accum[c] = last_alpha * last_color[c] + (1.0 - last_alpha) * accum[c];
      dL_dalpha += (g.rgb[c] - accum[c]) * dL_dC[c];
    }
    dL_dalpha *= T;
    last_alpha = alpha;
    for (int c = 0; c < 3; c++) last_color[c] = g.rgb[c];
    // alpha = opa * G (0.99クランプは到達しない前提で生成)
    grad[i].opa += dL_dalpha * G;
    const double dL_dG = dL_dalpha * g.opa;
    // G = exp(power)
    const double dpower = dL_dG * G;
    // power = -0.5(A dx² + C dy²) - B dx dy
    grad[i].conic[0] += dpower * (-0.5f * dx * dx);
    grad[i].conic[1] += dpower * (-dx * dy);
    grad[i].conic[2] += dpower * (-0.5f * dy * dy);
    const double ddx = dpower * (-(g.conic[0]*dx + g.conic[1]*dy));
    const double ddy = dpower * (-(g.conic[2]*dy + g.conic[1]*dx));
    grad[i].mean[0] += -ddx;   // dx = px - mean.x
    grad[i].mean[1] += -ddy;
  }
}

static void test_blend() {
  printf("[2] αブレンディング逆伝播\n");
  for (int trial = 0; trial < 8; trial++) {
    const int N = 6;
    std::vector<Gau> g(N);
    const double px = 10.0, py = 8.0;
    for (auto& q : g) {
      q.mean[0] = px + urand(-2, 2);
      q.mean[1] = py + urand(-2, 2);
      // 正定値conic
      double l1 = urand(0.05f, 0.4f), l2 = urand(0.05f, 0.4f), th = urand(0, 3.14f);
      double ct = cos(th), st = sin(th);
      q.conic[0] = ct*ct*l1 + st*st*l2;
      q.conic[2] = st*st*l1 + ct*ct*l2;
      q.conic[1] = ct*st*(l1 - l2);
      q.opa = urand(0.1f, 0.8f);
      for (int c = 0; c < 3; c++) q.rgb[c] = urand(0, 1);
    }
    const double dL_dC[3] = { urand(-1,1), urand(-1,1), urand(-1,1) };

    double C[3], Tf; int nc;
    blend_forward(g, px, py, C, &Tf, &nc);
    std::vector<Gau> grad(N);
    for (auto& q : grad) { q.mean[0]=q.mean[1]=q.opa=0; for(int c=0;c<3;c++){q.rgb[c]=0;q.conic[c]=0;} }
    blend_backward(g, px, py, Tf, nc, dL_dC, grad);

    auto loss = [&]() {
      double C2[3], T2; int n2;
      blend_forward(g, px, py, C2, &T2, &n2);
      return (double)dL_dC[0]*C2[0] + (double)dL_dC[1]*C2[1] + (double)dL_dC[2]*C2[2];
    };
    const double EPS = 1e-6;
    auto fd = [&](double* p) {
      double orig = *p;
      *p = orig + EPS; double Lp = loss();
      *p = orig - EPS; double Lm = loss();
      *p = orig;
      return (Lp - Lm) / (2*EPS);
    };
    char name[64];
    for (int i = 0; i < N; i++) {
      snprintf(name, 64, "t%d g%d dmean.x", trial, i); check(name, grad[i].mean[0], fd(&g[i].mean[0]));
      snprintf(name, 64, "t%d g%d dmean.y", trial, i); check(name, grad[i].mean[1], fd(&g[i].mean[1]));
      snprintf(name, 64, "t%d g%d dopa",    trial, i); check(name, grad[i].opa,     fd(&g[i].opa));
      snprintf(name, 64, "t%d g%d dconicA", trial, i); check(name, grad[i].conic[0], fd(&g[i].conic[0]));
      snprintf(name, 64, "t%d g%d dconicB", trial, i); check(name, grad[i].conic[1], fd(&g[i].conic[1]));
      snprintf(name, 64, "t%d g%d dconicC", trial, i); check(name, grad[i].conic[2], fd(&g[i].conic[2]));
      snprintf(name, 64, "t%d g%d drgb0",   trial, i); check(name, grad[i].rgb[0],  fd(&g[i].rgb[0]));
    }
  }
  printf("  done\n");
}

int main() {
  test_chain();
  test_blend();
  if (g_fail == 0) printf("\nALL GRADIENT CHECKS PASSED\n");
  else printf("\n%d CHECKS FAILED\n", g_fail);
  return g_fail ? 1 : 0;
}
