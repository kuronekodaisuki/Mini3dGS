// gs_math.h — 3D Gaussian Splatting の中核数学 (forward / backward)
// CUDAカーネルとCPUテストの両方から使う。__CUDACC__ 時は device 関数化。
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace gs {

constexpr float SH_C0 = 0.28209479177387814f;

HD float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
HD float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------
// クォータニオン (w,x,y,z) → 回転行列 (行優先 R[r*3+c])
// ---------------------------------------------------------------
HD void quat_to_R(const float q[4], float R[9]) {
  const float r = q[0], x = q[1], y = q[2], z = q[3];
  R[0] = 1.f - 2.f * (y * y + z * z);
  R[1] = 2.f * (x * y - r * z);
  R[2] = 2.f * (x * z + r * y);
  R[3] = 2.f * (x * y + r * z);
  R[4] = 1.f - 2.f * (x * x + z * z);
  R[5] = 2.f * (y * z - r * x);
  R[6] = 2.f * (x * z - r * y);
  R[7] = 2.f * (y * z + r * x);
  R[8] = 1.f - 2.f * (x * x + y * y);
}

HD void quat_normalize(const float q[4], float qn[4], float* norm_out) {
  float n = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
  if (n < 1e-12f) n = 1e-12f;
  for (int i = 0; i < 4; i++) qn[i] = q[i] / n;
  if (norm_out) *norm_out = n;
}

// 正規化の逆伝播: dL/dqn → dL/dq_raw
HD void quat_normalize_backward(const float qn[4], float norm,
                                const float dqn[4], float dqraw[4]) {
  float dot = qn[0]*dqn[0] + qn[1]*dqn[1] + qn[2]*dqn[2] + qn[3]*dqn[3];
  for (int i = 0; i < 4; i++) dqraw[i] = (dqn[i] - qn[i] * dot) / norm;
}

// ---------------------------------------------------------------
// 3D共分散: Σ = M Mᵀ, M = R(qn)・diag(exp(log_scale))
// cov6 = (Σxx, Σxy, Σxz, Σyy, Σyz, Σzz)
// ---------------------------------------------------------------
HD void compute_cov3d(const float log_scale[3], const float qn[4], float cov6[6]) {
  float R[9];
  quat_to_R(qn, R);
  const float sx = expf(log_scale[0]), sy = expf(log_scale[1]), sz = expf(log_scale[2]);
  float M[9] = {
    R[0]*sx, R[1]*sy, R[2]*sz,
    R[3]*sx, R[4]*sy, R[5]*sz,
    R[6]*sx, R[7]*sy, R[8]*sz
  };
  cov6[0] = M[0]*M[0] + M[1]*M[1] + M[2]*M[2];
  cov6[1] = M[0]*M[3] + M[1]*M[4] + M[2]*M[5];
  cov6[2] = M[0]*M[6] + M[1]*M[7] + M[2]*M[8];
  cov6[3] = M[3]*M[3] + M[4]*M[4] + M[5]*M[5];
  cov6[4] = M[3]*M[6] + M[4]*M[7] + M[5]*M[8];
  cov6[5] = M[6]*M[6] + M[7]*M[7] + M[8]*M[8];
}

// dL/dcov6 → dL/dlog_scale, dL/dqn (正規化済みクォータニオン空間)
// 規約: cov6 の非対角成分は「1パラメータが行列の2箇所に現れる」ものとして
//       dcov6 は両出現分を合算した全微分を受け取る。
HD void cov3d_backward(const float log_scale[3], const float qn[4],
                       const float dcov6[6],
                       float dlog_scale[3], float dqn[4]) {
  float R[9];
  quat_to_R(qn, R);
  const float s[3] = { expf(log_scale[0]), expf(log_scale[1]), expf(log_scale[2]) };
  float M[9] = {
    R[0]*s[0], R[1]*s[1], R[2]*s[2],
    R[3]*s[0], R[4]*s[1], R[5]*s[2],
    R[6]*s[0], R[7]*s[1], R[8]*s[2]
  };
  // G = D + Dᵀ (D: 行列の独立成分とみなした dL/dΣ)
  // 対角: G_ii = 2*dcov_ii、非対角: G_ij = dcov(その成分の全微分)
  const float G[9] = {
    2.f*dcov6[0], dcov6[1],     dcov6[2],
    dcov6[1],     2.f*dcov6[3], dcov6[4],
    dcov6[2],     dcov6[4],     2.f*dcov6[5]
  };
  // dL/dM = G M
  float dM[9];
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++)
      dM[r*3+c] = G[r*3+0]*M[0*3+c] + G[r*3+1]*M[1*3+c] + G[r*3+2]*M[2*3+c];
  // M[:,i] = R[:,i] * s_i
  // dL/ds_i = Σ_r dM[r][i] R[r][i],  dL/dlog_s = dL/ds * s
  for (int i = 0; i < 3; i++) {
    float ds = dM[0*3+i]*R[0*3+i] + dM[1*3+i]*R[1*3+i] + dM[2*3+i]*R[2*3+i];
    dlog_scale[i] = ds * s[i];
  }
  // dL/dR[r][i] = dM[r][i] * s_i
  float dR[9];
  for (int r = 0; r < 3; r++)
    for (int i = 0; i < 3; i++)
      dR[r*3+i] = dM[r*3+i] * s[i];
  // dR → dqn (R(q)の式を直接微分)
  const float r = qn[0], x = qn[1], y = qn[2], z = qn[3];
  dqn[0] = 2.f * ( z*(dR[3]-dR[1]) + y*(dR[2]-dR[6]) + x*(dR[7]-dR[5]) );
  dqn[1] = 2.f * ( y*(dR[1]+dR[3]) + z*(dR[2]+dR[6]) - 2.f*x*(dR[4]+dR[8]) + r*(dR[7]-dR[5]) );
  dqn[2] = 2.f * ( x*(dR[1]+dR[3]) - 2.f*y*(dR[0]+dR[8]) + z*(dR[5]+dR[7]) + r*(dR[2]-dR[6]) );
  dqn[3] = 2.f * ( x*(dR[2]+dR[6]) + y*(dR[5]+dR[7]) - 2.f*z*(dR[0]+dR[4]) + r*(dR[3]-dR[1]) );
}

// ---------------------------------------------------------------
// 2D共分散への射影 (EWA): cov2d = T Σ Tᵀ + 0.3 I,  T = J W (2x3)
// W: world→camera 回転 (行優先), t: カメラ空間の点
// 出力 (a, b, c) = (Σ2d_xx, Σ2d_xy, Σ2d_yy)
// ---------------------------------------------------------------
HD void compute_cov2d(const float cov6[6], const float W[9], const float t[3],
                      float fx, float fy, float tan_fovx, float tan_fovy,
                      float out_abc[3]) {
  const float limx = 1.3f * tan_fovx, limy = 1.3f * tan_fovy;
  const float tz = t[2];
  const float txc = clampf(t[0]/tz, -limx, limx) * tz;
  const float tyc = clampf(t[1]/tz, -limy, limy) * tz;
  const float J00 = fx / tz, J02 = -fx * txc / (tz*tz);
  const float J11 = fy / tz, J12 = -fy * tyc / (tz*tz);
  // T0 = J行0 × W, T1 = J行1 × W
  float T0[3], T1[3];
  for (int c = 0; c < 3; c++) {
    T0[c] = J00 * W[0*3+c] + J02 * W[2*3+c];
    T1[c] = J11 * W[1*3+c] + J12 * W[2*3+c];
  }
  const float S[9] = {
    cov6[0], cov6[1], cov6[2],
    cov6[1], cov6[3], cov6[4],
    cov6[2], cov6[4], cov6[5]
  };
  float ST0[3], ST1[3];
  for (int k = 0; k < 3; k++) {
    ST0[k] = S[k*3+0]*T0[0] + S[k*3+1]*T0[1] + S[k*3+2]*T0[2];
    ST1[k] = S[k*3+0]*T1[0] + S[k*3+1]*T1[1] + S[k*3+2]*T1[2];
  }
  out_abc[0] = T0[0]*ST0[0] + T0[1]*ST0[1] + T0[2]*ST0[2] + 0.3f;
  out_abc[1] = T0[0]*ST1[0] + T0[1]*ST1[1] + T0[2]*ST1[2];
  out_abc[2] = T1[0]*ST1[0] + T1[1]*ST1[1] + T1[2]*ST1[2] + 0.3f;
}

// dL/d(a,b,c) → dL/dcov6 (規約は cov3d_backward と同じ), dL/dt (カメラ空間)
HD void cov2d_backward(const float cov6[6], const float W[9], const float t[3],
                       float fx, float fy, float tan_fovx, float tan_fovy,
                       const float dabc[3],
                       float dcov6[6], float dt[3]) {
  const float limx = 1.3f * tan_fovx, limy = 1.3f * tan_fovy;
  const float tz = t[2], tz2 = tz*tz, tz3 = tz2*tz;
  const float txr = t[0]/tz, tyr = t[1]/tz;
  const float xm = (txr > -limx && txr < limx) ? 1.f : 0.f;  // clampの勾配マスク
  const float ym = (tyr > -limy && tyr < limy) ? 1.f : 0.f;
  const float txc = clampf(txr, -limx, limx) * tz;
  const float tyc = clampf(tyr, -limy, limy) * tz;
  const float J00 = fx / tz, J02 = -fx * txc / tz2;
  const float J11 = fy / tz, J12 = -fy * tyc / tz2;
  float T0[3], T1[3];
  for (int c = 0; c < 3; c++) {
    T0[c] = J00 * W[0*3+c] + J02 * W[2*3+c];
    T1[c] = J11 * W[1*3+c] + J12 * W[2*3+c];
  }
  const float S[9] = {
    cov6[0], cov6[1], cov6[2],
    cov6[1], cov6[3], cov6[4],
    cov6[2], cov6[4], cov6[5]
  };
  const float da = dabc[0], db = dabc[1], dc = dabc[2];

  // --- dΣ: a = T0ΣT0ᵀ → D += da T0ᵀT0;  b = T0ΣT1ᵀ → D += db T0ᵀT1;  c → dc T1ᵀT1
  // 格納規約: 対角は D_ii、非対角は D_ij + D_ji
  dcov6[0] = da*T0[0]*T0[0] + db*T0[0]*T1[0] + dc*T1[0]*T1[0];
  dcov6[3] = da*T0[1]*T0[1] + db*T0[1]*T1[1] + dc*T1[1]*T1[1];
  dcov6[5] = da*T0[2]*T0[2] + db*T0[2]*T1[2] + dc*T1[2]*T1[2];
  dcov6[1] = 2.f*da*T0[0]*T0[1] + db*(T0[0]*T1[1] + T0[1]*T1[0]) + 2.f*dc*T1[0]*T1[1];
  dcov6[2] = 2.f*da*T0[0]*T0[2] + db*(T0[0]*T1[2] + T0[2]*T1[0]) + 2.f*dc*T1[0]*T1[2];
  dcov6[4] = 2.f*da*T0[1]*T0[2] + db*(T0[1]*T1[2] + T0[2]*T1[1]) + 2.f*dc*T1[1]*T1[2];

  // --- dT: dT0 = 2 da (ΣT0) + db (ΣT1),  dT1 = 2 dc (ΣT1) + db (ΣT0)
  float ST0[3], ST1[3];
  for (int k = 0; k < 3; k++) {
    ST0[k] = S[k*3+0]*T0[0] + S[k*3+1]*T0[1] + S[k*3+2]*T0[2];
    ST1[k] = S[k*3+0]*T1[0] + S[k*3+1]*T1[1] + S[k*3+2]*T1[2];
  }
  float dT0[3], dT1[3];
  for (int k = 0; k < 3; k++) {
    dT0[k] = 2.f*da*ST0[k] + db*ST1[k];
    dT1[k] = 2.f*dc*ST1[k] + db*ST0[k];
  }
  // --- dJ: T0c = J00 W0c + J02 W2c → dJ00 = Σc dT0c W0c, dJ02 = Σc dT0c W2c
  const float dJ00 = dT0[0]*W[0] + dT0[1]*W[1] + dT0[2]*W[2];
  const float dJ02 = dT0[0]*W[6] + dT0[1]*W[7] + dT0[2]*W[8];
  const float dJ11 = dT1[0]*W[3] + dT1[1]*W[4] + dT1[2]*W[5];
  const float dJ12 = dT1[0]*W[6] + dT1[1]*W[7] + dT1[2]*W[8];
  // --- dt (カメラ空間)
  // J00 = fx/tz, J02 = -fx txc/tz², J11 = fy/tz, J12 = -fy tyc/tz²
  dt[0] = xm * dJ02 * (-fx / tz2);
  dt[1] = ym * dJ12 * (-fy / tz2);
  dt[2] = dJ00 * (-fx / tz2)
        + dJ11 * (-fy / tz2)
        + dJ02 * (2.f * fx * txc / tz3)
        + dJ12 * (2.f * fy * tyc / tz3);
}

// ---------------------------------------------------------------
// 2D共分散の逆行列 (conic) とその逆伝播
// conic = inv([[a,b],[b,c]]) = (c, -b, a)/det
// ---------------------------------------------------------------
HD bool compute_conic(const float abc[3], float conic[3]) {
  const float det = abc[0]*abc[2] - abc[1]*abc[1];
  if (det <= 0.f) return false;
  const float inv = 1.f / det;
  conic[0] = abc[2] * inv;
  conic[1] = -abc[1] * inv;
  conic[2] = abc[0] * inv;
  return true;
}

HD void conic_backward(const float abc[3], const float dconic[3], float dabc[3]) {
  const float a = abc[0], b = abc[1], c = abc[2];
  const float D = a*c - b*b;
  const float D2inv = 1.f / (D*D + 1e-12f);
  const float dCx = dconic[0], dCy = dconic[1], dCz = dconic[2];
  dabc[0] = D2inv * (-c*c*dCx + b*c*dCy + (D - a*c)*dCz);
  dabc[1] = D2inv * (2.f*b*c*dCx - (D + 2.f*b*b)*dCy + 2.f*a*b*dCz);
  dabc[2] = D2inv * ((D - a*c)*dCx + a*b*dCy - a*a*dCz);
}

// ---------------------------------------------------------------
// 透視投影 (ピクセル座標) とその逆伝播
// ---------------------------------------------------------------
HD void project_mean(const float t[3], float fx, float fy, float cx, float cy,
                     float mean2d[2]) {
  mean2d[0] = fx * t[0] / t[2] + cx;
  mean2d[1] = fy * t[1] / t[2] + cy;
}

HD void project_mean_backward(const float t[3], float fx, float fy,
                              const float dmean2d[2], float dt[3]) {
  const float tz = t[2], tz2 = tz*tz;
  dt[0] = dmean2d[0] * fx / tz;
  dt[1] = dmean2d[1] * fy / tz;
  dt[2] = -dmean2d[0] * fx * t[0] / tz2 - dmean2d[1] * fy * t[1] / tz2;
}

} // namespace gs
