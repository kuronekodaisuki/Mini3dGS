// rasterizer.cu — タイルベース微分可能ガウシアンラスタライザ + Adam
// 3D Gaussian Splatting (Kerbl et al. 2023) のアルゴリズムを実装。
// 勾配数式は gs_math.h に分離し、CPUテスト (tests/test_gradients.cpp) で
// 数値微分と照合済み。
#include "rasterizer.h"
#include "gs_math.h"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <cstdio>
#include <cstring>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

namespace {

constexpr int TILE = 16;
constexpr int BLOCK = TILE * TILE;

struct CamDev {
  float W[9], t[3];
  float fx, fy, cx, cy, tanx, tany;
  int width, height, tiles_x, tiles_y;
};

// ============================================================
// 前処理: 射影・2D共分散・conic・タイル数のカウント
// ============================================================
__global__ void preprocess_kernel(
    int N, CamDev cam,
    const float* __restrict__ pos, const float* __restrict__ log_scale,
    const float* __restrict__ rot, const float* __restrict__ opacity,
    const float* __restrict__ f_dc,
    // 出力
    float2* means2d, float* depths, float4* conic_opa, float4* rgba,
    int* radii, uint32_t* tiles_touched)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  radii[i] = 0;
  tiles_touched[i] = 0;

  const float p[3] = { pos[i*3], pos[i*3+1], pos[i*3+2] };
  float t[3];
  for (int r = 0; r < 3; r++)
    t[r] = cam.W[r*3]*p[0] + cam.W[r*3+1]*p[1] + cam.W[r*3+2]*p[2] + cam.t[r];
  if (t[2] < 0.2f) return;

  float qn[4];
  gs::quat_normalize(&rot[i*4], qn, nullptr);
  float cov6[6];
  gs::compute_cov3d(&log_scale[i*3], qn, cov6);
  float abc[3];
  gs::compute_cov2d(cov6, cam.W, t, cam.fx, cam.fy, cam.tanx, cam.tany, abc);
  float conic[3];
  if (!gs::compute_conic(abc, conic)) return;

  // 楕円の外接半径 (3σ)
  const float mid = 0.5f * (abc[0] + abc[2]);
  const float det = abc[0]*abc[2] - abc[1]*abc[1];
  const float rad = sqrtf(fmaxf(0.1f, mid*mid - det));
  const float lmax = mid + rad;
  const int radius = (int)ceilf(3.f * sqrtf(lmax));

  float m2[2];
  gs::project_mean(t, cam.fx, cam.fy, cam.cx, cam.cy, m2);

  // タイル範囲
  const int x0 = min(cam.tiles_x, max(0, (int)((m2[0] - radius) / TILE)));
  const int y0 = min(cam.tiles_y, max(0, (int)((m2[1] - radius) / TILE)));
  const int x1 = min(cam.tiles_x, max(0, (int)((m2[0] + radius + TILE - 1) / TILE)));
  const int y1 = min(cam.tiles_y, max(0, (int)((m2[1] + radius + TILE - 1) / TILE)));
  if ((x1 - x0) * (y1 - y0) == 0) return;

  const float opa = gs::sigmoidf(opacity[i]);
  float col[3];
  for (int c = 0; c < 3; c++)
    col[c] = fmaxf(0.f, 0.5f + gs::SH_C0 * f_dc[i*3+c]);

  means2d[i] = make_float2(m2[0], m2[1]);
  depths[i] = t[2];
  conic_opa[i] = make_float4(conic[0], conic[1], conic[2], opa);
  rgba[i] = make_float4(col[0], col[1], col[2], 0.f);
  radii[i] = radius;
  tiles_touched[i] = (uint32_t)((x1 - x0) * (y1 - y0));
}

// ============================================================
// (タイルID | 深度) キーの複製生成
// ============================================================
__global__ void duplicate_kernel(
    int N, CamDev cam,
    const float2* __restrict__ means2d, const float* __restrict__ depths,
    const int* __restrict__ radii, const uint32_t* __restrict__ offsets,
    uint64_t* keys, uint32_t* vals)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || radii[i] <= 0) return;
  uint32_t off = (i == 0) ? 0u : offsets[i-1];
  const float2 m = means2d[i];
  const int radius = radii[i];
  const int x0 = min(cam.tiles_x, max(0, (int)((m.x - radius) / TILE)));
  const int y0 = min(cam.tiles_y, max(0, (int)((m.y - radius) / TILE)));
  const int x1 = min(cam.tiles_x, max(0, (int)((m.x + radius + TILE - 1) / TILE)));
  const int y1 = min(cam.tiles_y, max(0, (int)((m.y + radius + TILE - 1) / TILE)));
  // 正のfloatのビットパターンは整数として単調 → そのままソートキーに使える
  uint32_t dbits = __float_as_uint(depths[i]);
  for (int ty = y0; ty < y1; ty++)
    for (int tx = x0; tx < x1; tx++) {
      uint64_t key = ((uint64_t)(ty * cam.tiles_x + tx) << 32) | dbits;
      keys[off] = key;
      vals[off] = (uint32_t)i;
      off++;
    }
}

__global__ void tile_ranges_kernel(int total, const uint64_t* __restrict__ keys,
                                   uint2* ranges) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const uint32_t tile = (uint32_t)(keys[i] >> 32);
  if (i == 0) ranges[tile].x = 0;
  else {
    const uint32_t prev = (uint32_t)(keys[i-1] >> 32);
    if (tile != prev) { ranges[prev].y = i; ranges[tile].x = i; }
  }
  if (i == total - 1) ranges[tile].y = total;
}

// ============================================================
// forward: タイル単位のαブレンディング
// ============================================================
__global__ void render_forward_kernel(
    CamDev cam, const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
    const float2* __restrict__ means2d, const float4* __restrict__ conic_opa,
    const float4* __restrict__ rgba,
    float* out_color /*3HW interleaved*/, float* final_T, uint32_t* n_contrib,
    int* hits /*[PRUNE] nullable: significance用ヒット数*/)
{
  const int tile_x = blockIdx.x, tile_y = blockIdx.y;
  const int px = tile_x * TILE + (threadIdx.x % TILE);
  const int py = tile_y * TILE + (threadIdx.x / TILE);
  const bool inside = (px < cam.width && py < cam.height);
  const int pix = py * cam.width + px;
  const float fpx = px + 0.5f, fpy = py + 0.5f;

  const uint2 range = ranges[tile_y * cam.tiles_x + tile_x];
  int todo = range.y - range.x;

  __shared__ uint32_t s_id[BLOCK];
  __shared__ float2 s_mean[BLOCK];
  __shared__ float4 s_co[BLOCK];
  __shared__ float4 s_rgb[BLOCK];

  float T = 1.f;
  float C[3] = {0, 0, 0};
  uint32_t contributor = 0, last_contributor = 0;
  bool done = !inside;

  for (int base = range.x; base < (int)range.y; base += BLOCK) {
    if (__syncthreads_count(done) == BLOCK) break;
    const int fetch = base + threadIdx.x;
    if (fetch < (int)range.y) {
      const uint32_t id = point_list[fetch];
      s_id[threadIdx.x] = id;
      s_mean[threadIdx.x] = means2d[id];
      s_co[threadIdx.x] = conic_opa[id];
      s_rgb[threadIdx.x] = rgba[id];
    }
    __syncthreads();
    const int cnt = min(BLOCK, (int)range.y - base);
    for (int j = 0; j < cnt && !done; j++) {
      contributor++;
      const float dx = fpx - s_mean[j].x, dy = fpy - s_mean[j].y;
      const float4 co = s_co[j];
      const float power = -0.5f*(co.x*dx*dx + co.z*dy*dy) - co.y*dx*dy;
      if (power > 0.f) continue;
      float alpha = co.w * __expf(power);
      if (alpha > 0.99f) alpha = 0.99f;
      if (alpha < 1.f/255.f) continue;
      const float testT = T * (1.f - alpha);
      if (testT < 1e-4f) { done = true; continue; }
      const float4 rgb = s_rgb[j];
      C[0] += rgb.x * alpha * T;
      C[1] += rgb.y * alpha * T;
      C[2] += rgb.z * alpha * T;
      T = testT;
      last_contributor = contributor;
      if (hits) atomicAdd(&hits[s_id[j]], 1);   // [PRUNE] significance用
    }
    __syncthreads();
  }
  (void)todo;
  if (inside) {
    out_color[pix*3+0] = C[0];
    out_color[pix*3+1] = C[1];
    out_color[pix*3+2] = C[2];
    final_T[pix] = T;
    n_contrib[pix] = last_contributor;
  }
}

// ============================================================
// L1損失と dL/dpixel
// ============================================================
__global__ void loss_grad_kernel(int W, int H,
    const float* __restrict__ out_color, const uint8_t* __restrict__ gt,
    float* dL_dpix, float* loss_accum, float grad_scale /*[DSSIM] L1側 (1-λ)*/)
{
  const int pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (pix >= W * H) return;
  const float invN = 1.f / (float)(W * H * 3);
  float local = 0.f;
  for (int c = 0; c < 3; c++) {
    const float diff = out_color[pix*3+c] - (float)gt[pix*3+c] / 255.f;
    dL_dpix[pix*3+c] = grad_scale * (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) * invN;
    local += fabsf(diff) * invN;
  }
  atomicAdd(loss_accum, local);
}

// ============================================================
// [DSSIM] D-SSIM 損失勾配。11x11ガウス窓(分離可能)。
//   CPU参照 tests/prune/test_ssim_cpu.cpp で数値微分と一致(L2相対誤差5.3e-6)を確認済み。
// ============================================================
__constant__ float g_ssim_w1d[11];   // 1Dガウス(sigma=1.5,総和1)。ホストで初期化

__global__ void ssim_conv_h(const float* __restrict__ src, float* __restrict__ dst, int W, int H) {
  const int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=W || y>=H) return;
  float a=0.f;
  #pragma unroll
  for (int k=-5;k<=5;k++){ int xx=x+k; if(xx<0||xx>=W) continue; a+=g_ssim_w1d[k+5]*src[(size_t)y*W+xx]; }
  dst[(size_t)y*W+x]=a;
}
__global__ void ssim_conv_v(const float* __restrict__ src, float* __restrict__ dst, int W, int H) {
  const int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=W || y>=H) return;
  float a=0.f;
  #pragma unroll
  for (int k=-5;k<=5;k++){ int yy=y+k; if(yy<0||yy>=H) continue; a+=g_ssim_w1d[k+5]*src[(size_t)yy*W+x]; }
  dst[(size_t)y*W+x]=a;
}
// 1チャンネルを平面に取り出し x,y,x²,y²,xy を作る
__global__ void ssim_extract(const float* __restrict__ img, const uint8_t* __restrict__ gt,
                             int c, int WH, float* x, float* y, float* xx, float* yy, float* xy) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=WH) return;
  const float xv=img[(size_t)i*3+c], yv=(float)gt[(size_t)i*3+c]/255.f;
  x[i]=xv; y[i]=yv; xx[i]=xv*xv; yy[i]=yv*yv; xy[i]=xv*yv;
}
// μ群 → Gマップ5枚 (A1,A2,B1,B2 経由)
__global__ void ssim_gmaps(const float* __restrict__ mx, const float* __restrict__ my,
                           const float* __restrict__ mxx, const float* __restrict__ myy,
                           const float* __restrict__ mxy, int WH,
                           float* Gmu, float* Gvx, float* GvxMu, float* Gxy, float* GxyMu) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=WH) return;
  const float C1=0.01f*0.01f, C2=0.03f*0.03f;
  const float ux=mx[i], uy=my[i];
  const float sx2=mxx[i]-ux*ux, sy2=myy[i]-uy*uy, sxy=mxy[i]-ux*uy;
  const float A1=2*ux*uy+C1, A2=2*sxy+C2, B1=ux*ux+uy*uy+C1, B2=sx2+sy2+C2;
  Gmu[i]  = 2.f*(uy*A2*B1 - ux*A1*A2)/(B1*B1*B2);
  Gvx[i]  = -A1*A2/(B1*B2*B2);
  Gxy[i]  = 2.f*A1/(B1*B2);
  GvxMu[i]= Gvx[i]*ux;
  GxyMu[i]= Gxy[i]*uy;
}
// T1..T5 と x,y から dL_dpix に λ寄与を加算
__global__ void ssim_combine(const float* __restrict__ x, const float* __restrict__ y,
                             const float* __restrict__ T1, const float* __restrict__ T2,
                             const float* __restrict__ T3, const float* __restrict__ T4,
                             const float* __restrict__ T5,
                             int c, int WH, float invM, float lambda, float* dL_dpix) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=WH) return;
  const float grad = -invM*( T1[i] + 2.f*x[i]*T2[i] - 2.f*T3[i] + y[i]*T4[i] - T5[i] );
  dL_dpix[(size_t)i*3+c] += lambda*grad;
}

// [PRUNE] Fisher: この視点の dopa(=dL/dopacity) を二乗加算
__global__ void fisher_accum_kernel(int n, const float* __restrict__ dopa, float* fisher_acc) {
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < n) fisher_acc[i] += dopa[i]*dopa[i];
}

// ============================================================
// backward (render): 後→前走査でガウシアン勾配をatomicAdd
// アルゴリズムはtests/test_gradients.cppで数値検証済み
// ============================================================
__global__ void render_backward_kernel(
    CamDev cam, const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
    const float2* __restrict__ means2d, const float4* __restrict__ conic_opa,
    const float4* __restrict__ rgba,
    const float* __restrict__ final_T, const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpix,
    float2* dmean2d, float4* dconic, float* dopa, float4* drgb)
{
  const int tile_x = blockIdx.x, tile_y = blockIdx.y;
  const int px = tile_x * TILE + (threadIdx.x % TILE);
  const int py = tile_y * TILE + (threadIdx.x / TILE);
  const bool inside = (px < cam.width && py < cam.height);
  const int pix = py * cam.width + px;
  const float fpx = px + 0.5f, fpy = py + 0.5f;

  const uint2 range = ranges[tile_y * cam.tiles_x + tile_x];
  const int total = range.y - range.x;

  __shared__ uint32_t s_id[BLOCK];
  __shared__ float2 s_mean[BLOCK];
  __shared__ float4 s_co[BLOCK];
  __shared__ float4 s_rgb[BLOCK];

  float T = inside ? final_T[pix] : 0.f;
  const uint32_t my_contrib = inside ? n_contrib[pix] : 0;
  float dLp[3] = {0,0,0};
  if (inside) {
    dLp[0] = dL_dpix[pix*3+0];
    dLp[1] = dL_dpix[pix*3+1];
    dLp[2] = dL_dpix[pix*3+2];
  }
  float accum[3] = {0,0,0};
  float last_alpha = 0.f, last_color[3] = {0,0,0};

  // 末尾バッチから前へ
  for (int base = ((total + BLOCK - 1) / BLOCK - 1) * BLOCK; base >= 0; base -= BLOCK) {
    const int fetch = range.x + base + threadIdx.x;
    if (fetch < (int)range.y) {
      const uint32_t id = point_list[fetch];
      s_id[threadIdx.x] = id;
      s_mean[threadIdx.x] = means2d[id];
      s_co[threadIdx.x] = conic_opa[id];
      s_rgb[threadIdx.x] = rgba[id];
    }
    __syncthreads();
    const int cnt = min(BLOCK, total - base);
    for (int j = cnt - 1; j >= 0; j--) {
      const uint32_t global_idx = base + j + 1;  // forwardのcontributor番号 (1始まり)
      if (!inside || global_idx > my_contrib) continue;
      const float dx = fpx - s_mean[j].x, dy = fpy - s_mean[j].y;
      const float4 co = s_co[j];
      const float power = -0.5f*(co.x*dx*dx + co.z*dy*dy) - co.y*dx*dy;
      if (power > 0.f) continue;
      const float G = __expf(power);
      float alpha = co.w * G;
      if (alpha > 0.99f) alpha = 0.99f;
      if (alpha < 1.f/255.f) continue;
      T = T / (1.f - alpha);

      const float4 rgb = s_rgb[j];
      const float col[3] = { rgb.x, rgb.y, rgb.z };
      float dL_dalpha = 0.f;
      for (int c = 0; c < 3; c++) {
        atomicAdd(((float*)&drgb[s_id[j]]) + c, alpha * T * dLp[c]);
        accum[c] = last_alpha * last_color[c] + (1.f - last_alpha) * accum[c];
        dL_dalpha += (col[c] - accum[c]) * dLp[c];
      }
      dL_dalpha *= T;
      last_alpha = alpha;
      last_color[0] = col[0]; last_color[1] = col[1]; last_color[2] = col[2];

      atomicAdd(&dopa[s_id[j]], dL_dalpha * G);
      const float dpower = dL_dalpha * co.w * G;
      atomicAdd(&dconic[s_id[j]].x, dpower * (-0.5f * dx * dx));
      atomicAdd(&dconic[s_id[j]].y, dpower * (-dx * dy));
      atomicAdd(&dconic[s_id[j]].z, dpower * (-0.5f * dy * dy));
      const float ddx = dpower * (-(co.x*dx + co.y*dy));
      const float ddy = dpower * (-(co.z*dy + co.y*dx));
      atomicAdd(&dmean2d[s_id[j]].x, -ddx);
      atomicAdd(&dmean2d[s_id[j]].y, -ddy);
    }
    __syncthreads();
  }
}

// ============================================================
// backward (preprocess): ピクセル空間勾配 → パラメータ勾配
// ============================================================
__global__ void preprocess_backward_kernel(
    int N, CamDev cam,
    const float* __restrict__ pos, const float* __restrict__ log_scale,
    const float* __restrict__ rot, const float* __restrict__ opacity,
    const float* __restrict__ f_dc, const int* __restrict__ radii,
    const float2* __restrict__ dmean2d, const float4* __restrict__ dconic,
    const float* __restrict__ dopa, const float4* __restrict__ drgb,
    float* g_pos, float* g_ls, float* g_rot, float* g_op, float* g_dc,
    float* grad_accum, int* denom, float* max_radii, int collect_stats)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || radii[i] <= 0) return;

  const float p[3] = { pos[i*3], pos[i*3+1], pos[i*3+2] };
  float t[3];
  for (int r = 0; r < 3; r++)
    t[r] = cam.W[r*3]*p[0] + cam.W[r*3+1]*p[1] + cam.W[r*3+2]*p[2] + cam.t[r];

  float qn[4], nrm;
  gs::quat_normalize(&rot[i*4], qn, &nrm);
  float cov6[6];
  gs::compute_cov3d(&log_scale[i*3], qn, cov6);
  float abc[3];
  gs::compute_cov2d(cov6, cam.W, t, cam.fx, cam.fy, cam.tanx, cam.tany, abc);

  // conic → cov2d
  const float4 dc4 = dconic[i];
  const float dconic3[3] = { dc4.x, dc4.y, dc4.z };
  float dabc[3];
  gs::conic_backward(abc, dconic3, dabc);
  // cov2d → cov3d, t
  float dcov6[6], dt[3];
  gs::cov2d_backward(cov6, cam.W, t, cam.fx, cam.fy, cam.tanx, cam.tany, dabc, dcov6, dt);
  // cov3d → log_scale, quat
  float dls[3], dqn[4], dqraw[4];
  gs::cov3d_backward(&log_scale[i*3], qn, dcov6, dls, dqn);
  gs::quat_normalize_backward(qn, nrm, dqn, dqraw);
  // mean2d → t
  const float2 dm2 = dmean2d[i];
  const float dm2a[2] = { dm2.x, dm2.y };
  float dt_m[3];
  gs::project_mean_backward(t, cam.fx, cam.fy, dm2a, dt_m);
  dt[0] += dt_m[0]; dt[1] += dt_m[1]; dt[2] += dt_m[2];
  // t → world座標 (Wᵀ dt)
  for (int c = 0; c < 3; c++)
    g_pos[i*3+c] = cam.W[0*3+c]*dt[0] + cam.W[1*3+c]*dt[1] + cam.W[2*3+c]*dt[2];

  for (int c = 0; c < 3; c++) g_ls[i*3+c] = dls[c];
  for (int c = 0; c < 4; c++) g_rot[i*4+c] = dqraw[c];

  // 不透明度: o = sigmoid(l)
  const float o = gs::sigmoidf(opacity[i]);
  g_op[i] = dopa[i] * o * (1.f - o);

  // 色: rgb = max(0, 0.5 + C0*dc)
  const float4 dr = drgb[i];
  const float drc[3] = { dr.x, dr.y, dr.z };
  for (int c = 0; c < 3; c++) {
    const float pre = 0.5f + gs::SH_C0 * f_dc[i*3+c];
    g_dc[i*3+c] = (pre > 0.f) ? gs::SH_C0 * drc[c] : 0.f;
  }

  if (collect_stats) {
    // 視空間勾配 (NDCスケール: ピクセル勾配 × 半解像度)
    const float gx = dm2.x * 0.5f * cam.width;
    const float gy = dm2.y * 0.5f * cam.height;
    grad_accum[i] += sqrtf(gx*gx + gy*gy);
    denom[i] += 1;
    max_radii[i] = fmaxf(max_radii[i], (float)radii[i]);
  }
}

// ============================================================
// Adam
// ============================================================
__global__ void adam_kernel(int n, float* param, const float* grad,
                            float* m, float* v, float lr, float b1, float b2,
                            float eps, float bc1, float bc2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = grad[i];
  const float mi = b1 * m[i] + (1.f - b1) * g;
  const float vi = b2 * v[i] + (1.f - b2) * g * g;
  m[i] = mi; v[i] = vi;
  param[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

__global__ void clamp_opacity_kernel(int n, float* op, float max_logit) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) op[i] = fminf(op[i], max_logit);
}

__global__ void to_u8_kernel(int n, const float* in, uint8_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (uint8_t)(fminf(1.f, fmaxf(0.f, in[i])) * 255.f + 0.5f);
}

} // namespace

// ============================================================
// GpuTrainer 実装
// ============================================================
struct GpuTrainer::Impl {
  size_t n = 0, cap = 0;
  // パラメータ + 勾配 + Adam状態
  float *pos=0, *ls=0, *rot=0, *op=0, *dc=0;
  float *g_pos=0, *g_ls=0, *g_rot=0, *g_op=0, *g_dc=0;
  float *m_pos=0, *v_pos=0, *m_ls=0, *v_ls=0, *m_rot=0, *v_rot=0,
        *m_op=0, *v_op=0, *m_dc=0, *v_dc=0;
  // densify統計
  float *grad_accum=0, *max_radii=0;
  int *denom=0;
  // [PRUNE] スコアバッファ (ガウシアン毎)
  float *fisher_acc=0; int *hits=0;
  // フレームバッファ等 (画像サイズで確保)
  int img_cap = 0;
  float *out_color=0, *final_T=0, *dL_dpix=0;
  uint32_t *n_contrib=0;
  uint8_t *gt_dev=0;
  float *ssim_buf=0;   // [DSSIM] np*22 のスクラッチ (平面22枚)
  bool ssim_win_ready=false;
  uint2 *tile_ranges=0; int tiles_cap = 0;
  // ガウシアン毎の中間バッファ
  float2 *means2d=0; float *depths=0; float4 *conic_opa=0, *rgba=0;
  int *radii=0; uint32_t *tiles_touched=0, *offsets=0;
  float2 *dmean2d=0; float4 *dconic_buf=0, *drgb_buf=0; float *dopa_buf=0;
  // キーバッファ
  uint64_t *keys=0; uint32_t *vals=0; size_t key_cap = 0;
  float *loss_dev=0;

  void ensure_capacity(size_t N) {
    if (N <= cap) { n = N; return; }
    free_gauss_buffers();
    cap = N + N / 2 + 1024;
    n = N;
    auto A = [&](void** p, size_t bytes) { CUDA_CHECK(cudaMalloc(p, bytes)); };
    A((void**)&pos, cap*3*4); A((void**)&ls, cap*3*4); A((void**)&rot, cap*4*4);
    A((void**)&op, cap*4); A((void**)&dc, cap*3*4);
    A((void**)&g_pos, cap*3*4); A((void**)&g_ls, cap*3*4); A((void**)&g_rot, cap*4*4);
    A((void**)&g_op, cap*4); A((void**)&g_dc, cap*3*4);
    A((void**)&m_pos, cap*3*4); A((void**)&v_pos, cap*3*4);
    A((void**)&m_ls, cap*3*4); A((void**)&v_ls, cap*3*4);
    A((void**)&m_rot, cap*4*4); A((void**)&v_rot, cap*4*4);
    A((void**)&m_op, cap*4); A((void**)&v_op, cap*4);
    A((void**)&m_dc, cap*3*4); A((void**)&v_dc, cap*3*4);
    A((void**)&grad_accum, cap*4); A((void**)&max_radii, cap*4); A((void**)&denom, cap*4);
    A((void**)&fisher_acc, cap*4); A((void**)&hits, cap*4);   // [PRUNE]
    A((void**)&means2d, cap*sizeof(float2)); A((void**)&depths, cap*4);
    A((void**)&conic_opa, cap*sizeof(float4)); A((void**)&rgba, cap*sizeof(float4));
    A((void**)&radii, cap*4); A((void**)&tiles_touched, cap*4); A((void**)&offsets, cap*4);
    A((void**)&dmean2d, cap*sizeof(float2)); A((void**)&dconic_buf, cap*sizeof(float4));
    A((void**)&drgb_buf, cap*sizeof(float4)); A((void**)&dopa_buf, cap*4);
    if (!loss_dev) A((void**)&loss_dev, 4);
  }
  void ensure_image(int W, int H) {
    const int np = W * H;
    if (np <= img_cap) return;
    if (out_color) { cudaFree(out_color); cudaFree(final_T); cudaFree(dL_dpix);
                     cudaFree(n_contrib); cudaFree(gt_dev); if (ssim_buf) cudaFree(ssim_buf); }
    img_cap = np;
    CUDA_CHECK(cudaMalloc(&out_color, (size_t)np*3*4));
    CUDA_CHECK(cudaMalloc(&final_T, (size_t)np*4));
    CUDA_CHECK(cudaMalloc(&dL_dpix, (size_t)np*3*4));
    CUDA_CHECK(cudaMalloc(&n_contrib, (size_t)np*4));
    CUDA_CHECK(cudaMalloc(&gt_dev, (size_t)np*3));
    CUDA_CHECK(cudaMalloc(&ssim_buf, (size_t)np*22*4));   // [DSSIM] 平面22枚
  }
  void ensure_tiles(int nt) {
    if (nt <= tiles_cap) return;
    if (tile_ranges) cudaFree(tile_ranges);
    tiles_cap = nt;
    CUDA_CHECK(cudaMalloc(&tile_ranges, (size_t)nt*sizeof(uint2)));
  }
  void ensure_keys(size_t total) {
    if (total <= key_cap) return;
    if (keys) { cudaFree(keys); cudaFree(vals); }
    key_cap = total + total / 2;
    CUDA_CHECK(cudaMalloc(&keys, key_cap*8));
    CUDA_CHECK(cudaMalloc(&vals, key_cap*4));
  }
  void free_gauss_buffers() {
    auto F = [](void* p){ if (p) cudaFree(p); };
    F(pos);F(ls);F(rot);F(op);F(dc);
    F(g_pos);F(g_ls);F(g_rot);F(g_op);F(g_dc);
    F(m_pos);F(v_pos);F(m_ls);F(v_ls);F(m_rot);F(v_rot);F(m_op);F(v_op);F(m_dc);F(v_dc);
    F(grad_accum);F(max_radii);F(denom);
    F(fisher_acc);F(hits);   // [PRUNE]
    F(means2d);F(depths);F(conic_opa);F(rgba);F(radii);F(tiles_touched);F(offsets);
    F(dmean2d);F(dconic_buf);F(drgb_buf);F(dopa_buf);
    pos=ls=rot=op=dc=g_pos=g_ls=g_rot=g_op=g_dc=nullptr;
    m_pos=v_pos=m_ls=v_ls=m_rot=v_rot=m_op=v_op=m_dc=v_dc=nullptr;
    grad_accum=max_radii=nullptr; denom=nullptr;
    fisher_acc=nullptr; hits=nullptr;   // [PRUNE]
    means2d=nullptr; depths=nullptr; conic_opa=rgba=nullptr;
    radii=nullptr; tiles_touched=offsets=nullptr;
    dmean2d=nullptr; dconic_buf=drgb_buf=nullptr; dopa_buf=nullptr;
  }

  // forward共通部 (preprocess→sort→ranges)。戻り値: 重複総数
  size_t forward_common(const CamDev& cd) {
    const int N = (int)n;
    const int TB = 256, GB = (N + TB - 1) / TB;
    preprocess_kernel<<<GB, TB>>>(N, cd, pos, ls, rot, op, dc,
        means2d, depths, conic_opa, rgba, radii, tiles_touched);
    thrust::inclusive_scan(thrust::device_pointer_cast(tiles_touched),
                           thrust::device_pointer_cast(tiles_touched + N),
                           thrust::device_pointer_cast(offsets));
    uint32_t total = 0;
    CUDA_CHECK(cudaMemcpy(&total, offsets + N - 1, 4, cudaMemcpyDeviceToHost));
    if (total == 0) return 0;
    ensure_keys(total);
    duplicate_kernel<<<GB, TB>>>(N, cd, means2d, depths, radii, offsets, keys, vals);
    thrust::sort_by_key(thrust::device_pointer_cast(keys),
                        thrust::device_pointer_cast(keys + total),
                        thrust::device_pointer_cast(vals));
    const int nt = cd.tiles_x * cd.tiles_y;
    ensure_tiles(nt);
    CUDA_CHECK(cudaMemset(tile_ranges, 0, (size_t)nt*sizeof(uint2)));
    const int GT = ((int)total + TB - 1) / TB;
    tile_ranges_kernel<<<GT, TB>>>((int)total, keys, tile_ranges);
    return total;
  }

  // [DSSIM] SSIM窓 (1Dガウス sigma=1.5) を一度だけ constant memory へ
  void ensure_ssim_window() {
    if (ssim_win_ready) return;
    float w[11]; float s=0.f; const float sig=1.5f;
    for (int i=0;i<11;i++){ float d=(float)(i-5); w[i]=expf(-d*d/(2*sig*sig)); s+=w[i]; }
    for (int i=0;i<11;i++) w[i]/=s;
    CUDA_CHECK(cudaMemcpyToSymbol(g_ssim_w1d, w, sizeof(w)));
    ssim_win_ready=true;
  }
  // [DSSIM] dL_dpix に λ·(dDSSIM/dx) を加算 (out_color と gt_dev を使用)
  void add_dssim_grad(int W, int H, float lambda) {
    ensure_ssim_window();
    const int WH=W*H;
    float* P=ssim_buf;
    float *sx=P+0*WH,*sy=P+1*WH,*sxx=P+2*WH,*syy=P+3*WH,*sxy=P+4*WH;
    float *mx=P+5*WH,*my=P+6*WH,*mxx=P+7*WH,*myy=P+8*WH,*mxy=P+9*WH;
    float *Gmu=P+10*WH,*Gvx=P+11*WH,*GvxMu=P+12*WH,*Gxy=P+13*WH,*GxyMu=P+14*WH;
    float *T1=P+15*WH,*T2=P+16*WH,*T3=P+17*WH,*T4=P+18*WH,*T5=P+19*WH;
    float *tmp=P+20*WH;
    const int TB=256, blk=(WH+TB-1)/TB;
    dim3 b2(16,16), g2((W+15)/16,(H+15)/16);
    auto CONV=[&](const float* src, float* dst){
      ssim_conv_h<<<g2,b2>>>(src,tmp,W,H);
      ssim_conv_v<<<g2,b2>>>(tmp,dst,W,H);
    };
    const float invM = 1.f/(float)(W*H*3);
    for (int c=0;c<3;c++){
      ssim_extract<<<blk,TB>>>(out_color, gt_dev, c, WH, sx,sy,sxx,syy,sxy);
      CONV(sx,mx); CONV(sy,my); CONV(sxx,mxx); CONV(syy,myy); CONV(sxy,mxy);
      ssim_gmaps<<<blk,TB>>>(mx,my,mxx,myy,mxy, WH, Gmu,Gvx,GvxMu,Gxy,GxyMu);
      CONV(Gmu,T1); CONV(Gvx,T2); CONV(GvxMu,T3); CONV(Gxy,T4); CONV(GxyMu,T5);
      ssim_combine<<<blk,TB>>>(sx,sy,T1,T2,T3,T4,T5, c, WH, invM, lambda, dL_dpix);
    }
  }
};

static CamDev make_camdev(const Camera& c) {
  CamDev d;
  memcpy(d.W, c.R, 9*4);
  memcpy(d.t, c.t, 3*4);
  d.fx = c.fx; d.fy = c.fy; d.cx = c.cx; d.cy = c.cy;
  d.tanx = c.width / (2.f * c.fx);
  d.tany = c.height / (2.f * c.fy);
  d.width = c.width; d.height = c.height;
  d.tiles_x = (c.width + TILE - 1) / TILE;
  d.tiles_y = (c.height + TILE - 1) / TILE;
  return d;
}

GpuTrainer::GpuTrainer() { impl_ = new Impl(); }
GpuTrainer::~GpuTrainer() { impl_->free_gauss_buffers(); delete impl_; }

void HostModel::resize(size_t N) {
  n = N;
  pos.resize(3*N); log_scale.resize(3*N); rot.resize(4*N);
  opacity.resize(N); f_dc.resize(3*N);
  m_pos.resize(3*N); v_pos.resize(3*N); m_ls.resize(3*N); v_ls.resize(3*N);
  m_rot.resize(4*N); v_rot.resize(4*N); m_op.resize(N); v_op.resize(N);
  m_dc.resize(3*N); v_dc.resize(3*N);
}

void GpuTrainer::upload(const HostModel& m) {
  impl_->ensure_capacity(m.n);
  n_ = m.n;
  auto U = [&](float* d, const std::vector<float>& h, size_t cnt) {
    if (h.size() >= cnt) CUDA_CHECK(cudaMemcpy(d, h.data(), cnt*4, cudaMemcpyHostToDevice));
    else CUDA_CHECK(cudaMemset(d, 0, cnt*4));
  };
  U(impl_->pos, m.pos, m.n*3); U(impl_->ls, m.log_scale, m.n*3);
  U(impl_->rot, m.rot, m.n*4); U(impl_->op, m.opacity, m.n);
  U(impl_->dc, m.f_dc, m.n*3);
  U(impl_->m_pos, m.m_pos, m.n*3); U(impl_->v_pos, m.v_pos, m.n*3);
  U(impl_->m_ls, m.m_ls, m.n*3); U(impl_->v_ls, m.v_ls, m.n*3);
  U(impl_->m_rot, m.m_rot, m.n*4); U(impl_->v_rot, m.v_rot, m.n*4);
  U(impl_->m_op, m.m_op, m.n); U(impl_->v_op, m.v_op, m.n);
  U(impl_->m_dc, m.m_dc, m.n*3); U(impl_->v_dc, m.v_dc, m.n*3);
  reset_densify_stats();
}

void GpuTrainer::download(HostModel& m) {
  m.resize(n_);
  auto D = [&](std::vector<float>& h, const float* d, size_t cnt) {
    CUDA_CHECK(cudaMemcpy(h.data(), d, cnt*4, cudaMemcpyDeviceToHost));
  };
  D(m.pos, impl_->pos, n_*3); D(m.log_scale, impl_->ls, n_*3);
  D(m.rot, impl_->rot, n_*4); D(m.opacity, impl_->op, n_);
  D(m.f_dc, impl_->dc, n_*3);
  D(m.m_pos, impl_->m_pos, n_*3); D(m.v_pos, impl_->v_pos, n_*3);
  D(m.m_ls, impl_->m_ls, n_*3); D(m.v_ls, impl_->v_ls, n_*3);
  D(m.m_rot, impl_->m_rot, n_*4); D(m.v_rot, impl_->v_rot, n_*4);
  D(m.m_op, impl_->m_op, n_); D(m.v_op, impl_->v_op, n_);
  D(m.m_dc, impl_->m_dc, n_*3); D(m.v_dc, impl_->v_dc, n_*3);
}

float GpuTrainer::step(const Camera& cam, const uint8_t* gt_rgb, int iter,
                       const TrainConfig& cfg, bool collect_stats) {
  Impl& I = *impl_;
  const CamDev cd = make_camdev(cam);
  I.ensure_image(cam.width, cam.height);
  const int np = cam.width * cam.height;
  CUDA_CHECK(cudaMemcpy(I.gt_dev, gt_rgb, (size_t)np*3, cudaMemcpyHostToDevice));

  const size_t total = I.forward_common(cd);
  if (total == 0) return -1.f;

  const dim3 tile_grid(cd.tiles_x, cd.tiles_y);
  render_forward_kernel<<<tile_grid, BLOCK>>>(cd, I.tile_ranges, I.vals,
      I.means2d, I.conic_opa, I.rgba, I.out_color, I.final_T, I.n_contrib, nullptr);

  CUDA_CHECK(cudaMemset(I.loss_dev, 0, 4));
  const int TB = 256;
  const float l1_scale = 1.f - cfg.lambda_dssim;   // [DSSIM]
  loss_grad_kernel<<<(np + TB - 1)/TB, TB>>>(cam.width, cam.height,
      I.out_color, I.gt_dev, I.dL_dpix, I.loss_dev, l1_scale);
  if (cfg.lambda_dssim > 0.f)                        // [DSSIM] dL_dpix += λ·dDSSIM
    I.add_dssim_grad(cam.width, cam.height, cfg.lambda_dssim);

  // 勾配バッファをゼロクリア
  const int N = (int)n_;
  CUDA_CHECK(cudaMemset(I.dmean2d, 0, (size_t)N*sizeof(float2)));
  CUDA_CHECK(cudaMemset(I.dconic_buf, 0, (size_t)N*sizeof(float4)));
  CUDA_CHECK(cudaMemset(I.drgb_buf, 0, (size_t)N*sizeof(float4)));
  CUDA_CHECK(cudaMemset(I.dopa_buf, 0, (size_t)N*4));
  CUDA_CHECK(cudaMemset(I.g_pos, 0, (size_t)N*3*4));
  CUDA_CHECK(cudaMemset(I.g_ls, 0, (size_t)N*3*4));
  CUDA_CHECK(cudaMemset(I.g_rot, 0, (size_t)N*4*4));
  CUDA_CHECK(cudaMemset(I.g_op, 0, (size_t)N*4));
  CUDA_CHECK(cudaMemset(I.g_dc, 0, (size_t)N*3*4));

  render_backward_kernel<<<tile_grid, BLOCK>>>(cd, I.tile_ranges, I.vals,
      I.means2d, I.conic_opa, I.rgba, I.final_T, I.n_contrib, I.dL_dpix,
      I.dmean2d, I.dconic_buf, I.dopa_buf, I.drgb_buf);

  const int GB = (N + TB - 1) / TB;
  preprocess_backward_kernel<<<GB, TB>>>(N, cd, I.pos, I.ls, I.rot, I.op, I.dc,
      I.radii, I.dmean2d, I.dconic_buf, I.dopa_buf, I.drgb_buf,
      I.g_pos, I.g_ls, I.g_rot, I.g_op, I.g_dc,
      I.grad_accum, I.denom, I.max_radii, collect_stats ? 1 : 0);

  // Adam (位置lrは指数減衰 × scene_extent)
  const float tprog = fminf(1.f, (float)iter / (float)cfg.iterations);
  const float lr_pos = cfg.scene_extent * cfg.lr_pos_init *
      expf(logf(cfg.lr_pos_final / cfg.lr_pos_init) * tprog);
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
  const float bc1 = 1.f - powf(b1, (float)iter + 1.f);
  const float bc2 = 1.f - powf(b2, (float)iter + 1.f);
  auto adam = [&](float* p, float* g, float* m, float* v, int cnt, float lr) {
    adam_kernel<<<(cnt + TB - 1)/TB, TB>>>(cnt, p, g, m, v, lr, b1, b2, eps, bc1, bc2);
  };
  adam(I.pos, I.g_pos, I.m_pos, I.v_pos, N*3, lr_pos);
  adam(I.ls, I.g_ls, I.m_ls, I.v_ls, N*3, cfg.lr_scale);
  adam(I.rot, I.g_rot, I.m_rot, I.v_rot, N*4, cfg.lr_rot);
  adam(I.op, I.g_op, I.m_op, I.v_op, N, cfg.lr_opacity);
  adam(I.dc, I.g_dc, I.m_dc, I.v_dc, N*3, cfg.lr_dc);

  float loss = 0;
  CUDA_CHECK(cudaMemcpy(&loss, I.loss_dev, 4, cudaMemcpyDeviceToHost));
  return loss;
}

void GpuTrainer::render(const Camera& cam, std::vector<uint8_t>& out_rgb) {
  Impl& I = *impl_;
  const CamDev cd = make_camdev(cam);
  I.ensure_image(cam.width, cam.height);
  const size_t total = I.forward_common(cd);
  const int np = cam.width * cam.height;
  out_rgb.assign((size_t)np*3, 0);
  if (total == 0) return;
  const dim3 tile_grid(cd.tiles_x, cd.tiles_y);
  render_forward_kernel<<<tile_grid, BLOCK>>>(cd, I.tile_ranges, I.vals,
      I.means2d, I.conic_opa, I.rgba, I.out_color, I.final_T, I.n_contrib, nullptr);
  // u8変換 (gt_devを一時バッファに流用)
  const int TB = 256;
  to_u8_kernel<<<(np*3 + TB - 1)/TB, TB>>>(np*3, I.out_color, I.gt_dev);
  CUDA_CHECK(cudaMemcpy(out_rgb.data(), I.gt_dev, (size_t)np*3, cudaMemcpyDeviceToHost));
}

void GpuTrainer::get_densify_stats(std::vector<float>& grad_accum,
                                   std::vector<int>& denom,
                                   std::vector<float>& max_radii) {
  grad_accum.resize(n_); denom.resize(n_); max_radii.resize(n_);
  CUDA_CHECK(cudaMemcpy(grad_accum.data(), impl_->grad_accum, n_*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(denom.data(), impl_->denom, n_*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(max_radii.data(), impl_->max_radii, n_*4, cudaMemcpyDeviceToHost));
}

void GpuTrainer::reset_densify_stats() {
  CUDA_CHECK(cudaMemset(impl_->grad_accum, 0, n_*4));
  CUDA_CHECK(cudaMemset(impl_->denom, 0, n_*4));
  CUDA_CHECK(cudaMemset(impl_->max_radii, 0, n_*4));
}

void GpuTrainer::clamp_opacity(float max_opacity) {
  const float max_logit = logf(max_opacity / (1.f - max_opacity));
  const int TB = 256;
  clamp_opacity_kernel<<<((int)n_ + TB - 1)/TB, TB>>>((int)n_, impl_->op, max_logit);
}

// [PRUNE] ============ 枝刈りスコア (方針A) ============
void GpuTrainer::score_reset() {
  CUDA_CHECK(cudaMemset(impl_->fisher_acc, 0, n_*4));
  CUDA_CHECK(cudaMemset(impl_->hits, 0, n_*4));
}

void GpuTrainer::score_accumulate(const Camera& cam, const uint8_t* gt_rgb, bool fisher) {
  Impl& I = *impl_;
  const CamDev cd = make_camdev(cam);
  I.ensure_image(cam.width, cam.height);
  const int np = cam.width * cam.height;
  const int N = (int)n_;
  const int TB = 256;
  CUDA_CHECK(cudaMemcpy(I.gt_dev, gt_rgb, (size_t)np*3, cudaMemcpyHostToDevice));
  const size_t total = I.forward_common(cd);
  if (total == 0) return;
  const dim3 tile_grid(cd.tiles_x, cd.tiles_y);
  // significance: hits を積算 / Fisher: hits不要
  render_forward_kernel<<<tile_grid, BLOCK>>>(cd, I.tile_ranges, I.vals,
      I.means2d, I.conic_opa, I.rgba, I.out_color, I.final_T, I.n_contrib,
      fisher ? nullptr : I.hits);
  if (fisher) {
    // L1基準 (D-SSIMなし) の dL/dopacity をこの視点分だけ求め、二乗加算
    CUDA_CHECK(cudaMemset(I.loss_dev, 0, 4));
    loss_grad_kernel<<<(np + TB - 1)/TB, TB>>>(cam.width, cam.height,
        I.out_color, I.gt_dev, I.dL_dpix, I.loss_dev, 1.f);
    CUDA_CHECK(cudaMemset(I.dmean2d, 0, (size_t)N*sizeof(float2)));
    CUDA_CHECK(cudaMemset(I.dconic_buf, 0, (size_t)N*sizeof(float4)));
    CUDA_CHECK(cudaMemset(I.drgb_buf, 0, (size_t)N*sizeof(float4)));
    CUDA_CHECK(cudaMemset(I.dopa_buf, 0, (size_t)N*4));
    render_backward_kernel<<<tile_grid, BLOCK>>>(cd, I.tile_ranges, I.vals,
        I.means2d, I.conic_opa, I.rgba, I.final_T, I.n_contrib, I.dL_dpix,
        I.dmean2d, I.dconic_buf, I.dopa_buf, I.drgb_buf);
    fisher_accum_kernel<<<(N + TB - 1)/TB, TB>>>(N, I.dopa_buf, I.fisher_acc);
  }
}

void GpuTrainer::get_scores(std::vector<float>& fisher_acc, std::vector<int>& hits) {
  fisher_acc.resize(n_); hits.resize(n_);
  CUDA_CHECK(cudaMemcpy(fisher_acc.data(), impl_->fisher_acc, n_*4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hits.data(), impl_->hits, n_*4, cudaMemcpyDeviceToHost));
}
