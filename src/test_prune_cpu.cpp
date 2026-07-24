// test_prune_cpu.cpp — 方針A(感度スコアによる一括枝刈り+fine-tune)をCPU参照で実測。
//   検証済みの cpu_ref.h (= rasterizer.cu と同一式) の上で:
//     1) 過剰パラメータのモデルを合成シーンに学習
//     2) Fisher感度 と significance の2スコアを算出
//     3) 各keep率で 一括刈り → fine-tune → PSNR/L1 比較
//        (random / opacity のナイーブ刈りも並べて、スコアが効くか検証)
//
//   g++ -O2 -std=c++17 -I../src test_prune_cpu.cpp -o test_prune_cpu && ./test_prune_cpu
#include "cpu_ref.h"

// ---- スコア算出用の1視点パス ----
// Fisher: この視点の dL/d(opacity_i) を画素で集約 (後で二乗して視点間で加算)
// hits  : この視点で gaussian i が実際に塗った画素数 (significance用)
static void score_view(const Model& md, const Cam& cam, const std::vector<uint8_t>& gt,
                       std::vector<float>& dopa_view, std::vector<int>& hits_view) {
  Pre pre; preprocess(md, cam, pre);
  const int n = md.n;
  std::fill(dopa_view.begin(), dopa_view.end(), 0.f);
  std::fill(hits_view.begin(), hits_view.end(), 0);
  const float invN = 1.f / (float)(cam.W * cam.H * 3);
  struct Contrib { int id; float alpha, G, dx, dy; };
  std::vector<Contrib> list; list.reserve(256);

  for (int py = 0; py < cam.H; py++)
    for (int px = 0; px < cam.W; px++) {
      const float fpx = px + 0.5f, fpy = py + 0.5f;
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
        hits_view[oi]++;                      // significance: 塗った画素を1つ計上
      }
      const size_t pix = (size_t)py*cam.W + px;
      float dLp[3];
      for (int c = 0; c < 3; c++) {
        const float diff = C[c] - (float)gt[pix*3+c] / 255.f;
        dLp[c] = (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) * invN;
      }
      // backward (train_step と同一) — dL/d(opacity) だけ集約
      float accum[3] = {0,0,0}, last_alpha = 0.f, last_color[3] = {0,0,0};
      for (int k = (int)list.size() - 1; k >= 0; k--) {
        const Contrib& cb = list[k];
        T = T / (1.f - cb.alpha);
        const float* col = &pre.col[cb.id*3];
        float dL_dalpha = 0.f;
        for (int c = 0; c < 3; c++) {
          accum[c] = last_alpha * last_color[c] + (1.f - last_alpha) * accum[c];
          dL_dalpha += (col[c] - accum[c]) * dLp[c];
        }
        dL_dalpha *= T;
        last_alpha = cb.alpha;
        for (int c = 0; c < 3; c++) last_color[c] = col[c];
        dopa_view[cb.id] += dL_dalpha * cb.G;   // dL/d(pre.opa) = dL/dalpha * G
      }
    }
}

// 全視点でスコアを集計。keep用なので「高い=重要」。
//   fisher[i]  = opacity_i^2 * Σ_view (dL/dopacity_i)^2   … OBD流の削除コスト推定
//   signif[i]  = opacity_i   * Σ_view hits_i * vol_i^(1/3) … LightGaussian流の重要度
static void compute_scores(const Model& md, const std::vector<Cam>& cams,
                           const std::vector<std::vector<uint8_t>>& gts,
                           std::vector<float>& fisher, std::vector<float>& signif) {
  const int n = md.n;
  fisher.assign(n, 0.f); signif.assign(n, 0.f);
  std::vector<float> dopa(n), fisher_acc(n, 0.f), sig_acc(n, 0.f);
  std::vector<int> hits(n);
  for (size_t v = 0; v < cams.size(); v++) {
    score_view(md, cams[v], gts[v], dopa, hits);
    for (int i = 0; i < n; i++) {
      fisher_acc[i] += dopa[i] * dopa[i];       // 視点間で二乗和 (経験Fisher)
      const float opa = gs::sigmoidf(md.op[i]);
      const float vol = std::exp(md.ls[i*3]) * std::exp(md.ls[i*3+1]) * std::exp(md.ls[i*3+2]);
      sig_acc[i] += opa * (float)hits[i] * std::cbrt(std::max(vol, 1e-12f));
    }
  }
  for (int i = 0; i < n; i++) {
    const float opa = gs::sigmoidf(md.op[i]);
    fisher[i] = opa * opa * fisher_acc[i];      // ΔL ≈ ½ H α²  (定数½は順位に無関係)
    signif[i] = sig_acc[i];
  }
}

// score 昇順で下位を刈り、keep率だけ残した新Modelを返す (Adamはゼロ初期化)
static Model prune_by_score(const Model& md, const std::vector<float>& score, float keep_ratio) {
  const int n = md.n;
  const int keep = std::max(1, (int)std::lround(n * keep_ratio));
  std::vector<int> idx(n); std::iota(idx.begin(), idx.end(), 0);
  // score 降順 (高い順) で keep 個を採用
  std::partial_sort(idx.begin(), idx.begin()+keep, idx.end(),
                    [&](int a, int b){ return score[a] > score[b]; });
  idx.resize(keep);
  std::sort(idx.begin(), idx.end());            // 元順を保つ(再現性)
  Model out; out.init(keep);
  for (int j = 0; j < keep; j++) {
    const int i = idx[j];
    for (int c=0;c<3;c++) out.pos[j*3+c] = md.pos[i*3+c];
    for (int c=0;c<3;c++) out.ls [j*3+c] = md.ls [i*3+c];
    for (int c=0;c<4;c++) out.rot[j*4+c] = md.rot[i*4+c];
    out.op[j] = md.op[i];
    for (int c=0;c<3;c++) out.dc [j*3+c] = md.dc [i*3+c];
  }
  return out;
}

static float eval_psnr(const Model& md, const std::vector<Cam>& cams,
                       const std::vector<std::vector<uint8_t>>& gts) {
  double mse = 0; size_t cnt = 0;
  for (size_t v = 0; v < cams.size(); v++) {
    std::vector<float> img; render(md, cams[v], img);
    for (size_t k = 0; k < img.size(); k++) {
      const float d = gs::clampf(img[k],0.f,1.f) - (float)gts[v][k]/255.f;
      mse += d*d; cnt++;
    }
  }
  return 10.f * std::log10(1.f / (float)(mse / cnt));
}

// fine-tune (main.cpp と同じlr。iters回)
static void finetune(Model& md, const std::vector<Cam>& cams,
                     const std::vector<std::vector<uint8_t>>& gts, int iters, float dist) {
  const float extent = dist * 1.1f;
  const float lr_pos_i = 1.6e-4f*extent, lr_pos_f = 1.6e-6f*extent;
  for (int it = 1; it <= iters; it++) {
    const int v = (it-1) % (int)cams.size();
    train_step(md, cams[v], gts[v]);
    const float tprog = (float)it/iters;
    const float lr_pos = lr_pos_i * std::exp(std::log(lr_pos_f/lr_pos_i)*tprog);
    adam(md.pos, md.g_pos, &md.m_[0],       &md.v_[0],       lr_pos, it);
    adam(md.ls,  md.g_ls,  &md.m_[3*md.n],  &md.v_[3*md.n],  5e-3f,  it);
    adam(md.rot, md.g_rot, &md.m_[6*md.n],  &md.v_[6*md.n],  1e-3f,  it);
    adam(md.op,  md.g_op,  &md.m_[10*md.n], &md.v_[10*md.n], 5e-2f,  it);
    adam(md.dc,  md.g_dc,  &md.m_[11*md.n], &md.v_[11*md.n], 2.5e-3f,it);
  }
}

// 1シーン(seed)で: 学習→スコア→各keep率×各手法で PSNR(刈直後/FT後) を返す
struct Cell { float raw, ft; };
static void run_scene(unsigned seed, const std::vector<float>& ratios, int FT,
                      std::vector<std::vector<Cell>>& out /*[ratio][method]*/,
                      float& base_psnr_out) {
  std::mt19937 rng(seed);
  auto U = [&](float a, float b){ return std::uniform_real_distribution<float>(a,b)(rng); };

  Model target; target.init(30);
  for (int i = 0; i < target.n; i++) {
    for (int c=0;c<3;c++) target.pos[i*3+c] = U(-0.7f,0.7f);
    for (int c=0;c<3;c++) target.ls[i*3+c]  = std::log(U(0.08f,0.2f));
    for (int c=0;c<4;c++) target.rot[i*4+c] = U(-1,1);
    target.op[i] = U(1.5f,3.f);
    for (int c=0;c<3;c++) target.dc[i*3+c]  = (U(0.1f,0.9f)-0.5f)/gs::SH_C0;
  }
  const int W=64,H=64; const float DIST=3.5f;
  std::vector<Cam> cams; std::vector<std::vector<uint8_t>> gts;
  for (int v=0; v<4; v++) {
    Cam cam = make_cam(v*1.5708f, 0.35f, DIST, W, H, 80.f);
    std::vector<float> img; render(target, cam, img);
    std::vector<uint8_t> q(img.size());
    for (size_t k=0;k<img.size();k++) q[k]=(uint8_t)std::lround(gs::clampf(img[k],0,1)*255.f);
    cams.push_back(cam); gts.push_back(std::move(q));
  }

  const int N0 = 160;
  Model md; md.init(N0);
  for (int i=0;i<md.n;i++) {
    for (int c=0;c<3;c++) md.pos[i*3+c] = U(-0.8f,0.8f);
    for (int c=0;c<3;c++) md.ls[i*3+c]  = std::log(0.12f);
    md.rot[i*4]=1.f; md.rot[i*4+1]=U(-0.1f,0.1f); md.rot[i*4+2]=U(-0.1f,0.1f); md.rot[i*4+3]=U(-0.1f,0.1f);
    md.op[i]=0.f; for (int c=0;c<3;c++) md.dc[i*3+c]=0.f;
  }
  const int iters=700;
  const float extent=DIST*1.1f, lr_pos_i=1.6e-4f*extent, lr_pos_f=1.6e-6f*extent;
  for (int it=1; it<=iters; it++) {
    const int v=(it-1)%4; train_step(md, cams[v], gts[v]);
    const float tprog=(float)it/iters;
    const float lr_pos=lr_pos_i*std::exp(std::log(lr_pos_f/lr_pos_i)*tprog);
    adam(md.pos, md.g_pos, &md.m_[0],       &md.v_[0],       lr_pos, it);
    adam(md.ls,  md.g_ls,  &md.m_[3*md.n],  &md.v_[3*md.n],  5e-3f,  it);
    adam(md.rot, md.g_rot, &md.m_[6*md.n],  &md.v_[6*md.n],  1e-3f,  it);
    adam(md.op,  md.g_op,  &md.m_[10*md.n], &md.v_[10*md.n], 5e-2f,  it);
    adam(md.dc,  md.g_dc,  &md.m_[11*md.n], &md.v_[11*md.n], 2.5e-3f,it);
  }
  base_psnr_out = eval_psnr(md, cams, gts);

  std::vector<float> fisher, signif;
  compute_scores(md, cams, gts, fisher, signif);
  std::vector<float> opascore(N0), randscore(N0);
  std::mt19937 rr(seed*97+1);
  for (int i=0;i<N0;i++){ opascore[i]=gs::sigmoidf(md.op[i]); randscore[i]=std::uniform_real_distribution<float>(0,1)(rr); }
  std::vector<const std::vector<float>*> S = {&fisher,&signif,&opascore,&randscore};

  out.assign(ratios.size(), std::vector<Cell>(4));
  for (size_t ri=0; ri<ratios.size(); ri++)
    for (int mi=0; mi<4; mi++) {
      Model pm = prune_by_score(md, *S[mi], ratios[ri]);
      const float raw = eval_psnr(pm, cams, gts);
      finetune(pm, cams, gts, FT, DIST);
      const float ft = eval_psnr(pm, cams, gts);
      out[ri][mi] = {raw, ft};
    }
}

int main() {
  const std::vector<float> ratios = {0.60f, 0.40f, 0.25f, 0.15f};
  const int FT = 200;
  const std::vector<unsigned> seeds = {7, 21, 99};
  const char* mname[4] = {"Fisher感度","significance","opacity","random"};

  // 平均集計
  std::vector<std::vector<Cell>> avg(ratios.size(), std::vector<Cell>(4, {0,0}));
  float base_avg = 0;
  printf("=== 方針A 枝刈り実測 (N=160→keep, 4視点, 学習700 + FT%d, %zuシーン平均) ===\n\n", FT, seeds.size());
  for (unsigned s : seeds) {
    std::vector<std::vector<Cell>> r; float bp;
    run_scene(s, ratios, FT, r, bp);
    base_avg += bp/seeds.size();
    for (size_t ri=0;ri<ratios.size();ri++) for (int mi=0;mi<4;mi++){
      avg[ri][mi].raw += r[ri][mi].raw/seeds.size();
      avg[ri][mi].ft  += r[ri][mi].ft /seeds.size();
    }
    printf("  seed %2u 完了\n", s);
  }

  printf("\n[PSNR dB, 刈直後→FT後]  基準(無刈り)平均 = %.2f dB\n", base_avg);
  printf("%-8s %6s", "keep率", "残数");
  for (int mi=0;mi<4;mi++) printf(" | %-18s", mname[mi]);
  printf("\n%-8s %6s", "", "");
  for (int mi=0;mi<4;mi++) printf(" | %-18s", "刈直後 → FT後");
  printf("\n%s\n", std::string(8+7+4*22, '-').c_str());
  for (size_t ri=0; ri<ratios.size(); ri++) {
    printf("%5.0f%%  %6d", ratios[ri]*100, (int)std::lround(160*ratios[ri]));
    for (int mi=0;mi<4;mi++) printf(" | %5.2f → %5.2f    ", avg[ri][mi].raw, avg[ri][mi].ft);
    printf("\n");
  }
  printf("\n読み方: 刈直後が高い=重要gaussianを残せている / FT後が基準に近い=その圧縮率で回復可。\n");
  printf("        Fisher・significance が opacity・random を上回れば方針Aは有効。\n");
  return 0;
}

// (旧単一シーンmainは run_scene に統合)
