// test_ssim_cpu.cpp — D-SSIM 損失と画像勾配を実装し、
//   (1) 勾配を中心差分で検証、(2) L1のみ vs L1+D-SSIM の学習を比較。
//   検証済み cpu_ref.h (= rasterizer.cu と同一レンダラ/backward) の上で動かす。
//
//   g++ -O2 -std=c++17 -I../src test_ssim_cpu.cpp -o test_ssim_cpu && ./test_ssim_cpu
#include "cpu_ref.h"

// ---------- 11x11 ガウス窓 (sigma=1.5, 総和1) ----------
static const int WR = 5;                 // 半径 (11x11)
static float WIN[11*11];
static void init_window() {
  double s = 0; const double sig = 1.5;
  for (int dy=-WR; dy<=WR; dy++) for (int dx=-WR; dx<=WR; dx++) {
    double g = std::exp(-(dx*dx+dy*dy)/(2*sig*sig));
    WIN[(dy+WR)*11+(dx+WR)] = (float)g; s += g;
  }
  for (int i=0;i<121;i++) WIN[i] /= (float)s;
}
// ゼロ埋め畳み込み (窓は対称なので backward の畳み込みも同じ窓でよい)
static void conv(const std::vector<float>& src, std::vector<float>& dst, int W, int H) {
  dst.assign((size_t)W*H, 0.f);
  for (int y=0;y<H;y++) for (int x=0;x<W;x++) {
    float acc=0;
    for (int dy=-WR;dy<=WR;dy++){ int yy=y+dy; if(yy<0||yy>=H) continue;
      for (int dx=-WR;dx<=WR;dx++){ int xx=x+dx; if(xx<0||xx>=W) continue;
        acc += WIN[(dy+WR)*11+(dx+WR)] * src[(size_t)yy*W+xx]; } }
    dst[(size_t)y*W+x]=acc;
  }
}

static const float C1 = 0.01f*0.01f, C2 = 0.03f*0.03f;  // データ範囲 L=1

// 1チャンネルの SSIM マップ平均(=SSIM値)を返す。grad!=null なら dLoss/dx も書く
// Loss項 = 1 - mean(SSIM)。M で正規化 (全体で 1/(W*H*3) に揃える)
static float ssim_channel(const std::vector<float>& x, const std::vector<float>& y,
                          int W, int H, float invM, std::vector<float>* grad) {
  const size_t P=(size_t)W*H;
  std::vector<float> mx,my,x2,y2,xy, mxx,myy,mxy;
  std::vector<float> xx(P),yy(P),xyp(P);
  for (size_t i=0;i<P;i++){ xx[i]=x[i]*x[i]; yy[i]=y[i]*y[i]; xyp[i]=x[i]*y[i]; }
  conv(x,mx,W,H); conv(y,my,W,H);
  conv(xx,mxx,W,H); conv(yy,myy,W,H); conv(xyp,mxy,W,H);
  std::vector<float> sx2(P),sy2(P),sxy(P),A1(P),A2(P),B1(P),B2(P),ssim(P);
  double acc=0;
  for (size_t i=0;i<P;i++){
    const float ux=mx[i],uy=my[i];
    sx2[i]=mxx[i]-ux*ux; sy2[i]=myy[i]-uy*uy; sxy[i]=mxy[i]-ux*uy;
    A1[i]=2*ux*uy+C1; A2[i]=2*sxy[i]+C2; B1[i]=ux*ux+uy*uy+C1; B2[i]=sx2[i]+sy2[i]+C2;
    ssim[i]=(A1[i]*A2[i])/(B1[i]*B2[i]); acc+=ssim[i];
  }
  const float meanS=(float)(acc/P);
  if (grad) {
    std::vector<float> Gmu(P),Gvx(P),Gxy(P),GvxMu(P),GxyMu(P);
    for (size_t i=0;i<P;i++){
      const float ux=mx[i],uy=my[i];
      Gmu[i]=2.f*(uy*A2[i]*B1[i]-ux*A1[i]*A2[i])/(B1[i]*B1[i]*B2[i]);
      Gvx[i]=-A1[i]*A2[i]/(B1[i]*B2[i]*B2[i]);
      Gxy[i]=2.f*A1[i]/(B1[i]*B2[i]);
      GvxMu[i]=Gvx[i]*ux; GxyMu[i]=Gxy[i]*uy;
    }
    std::vector<float> T1,T2,T3,T4,T5;
    conv(Gmu,T1,W,H); conv(Gvx,T2,W,H); conv(GvxMu,T3,W,H); conv(Gxy,T4,W,H); conv(GxyMu,T5,W,H);
    for (size_t i=0;i<P;i++)
      (*grad)[i] += -invM * ( T1[i] + 2.f*x[i]*T2[i] - 2.f*T3[i] + y[i]*T4[i] - T5[i] );
  }
  return meanS;
}

// 画像(W*H*3, インタリーブ)に対する D-SSIM損失(=1-mSSIM)と勾配。grad はインタリーブ
static float dssim_loss(const std::vector<float>& img, const std::vector<float>& gt,
                        int W, int H, std::vector<float>* grad) {
  const size_t P=(size_t)W*H;
  const float invM = 1.f/(float)(W*H*3);
  std::vector<float> xc(P),yc(P),gc;
  if (grad){ grad->assign(P*3,0.f); gc.assign(P,0.f); }
  double mS=0;
  for (int c=0;c<3;c++){
    for (size_t i=0;i<P;i++){ xc[i]=img[i*3+c]; yc[i]=gt[i*3+c]; }
    if (grad) std::fill(gc.begin(),gc.end(),0.f);
    mS += ssim_channel(xc,yc,W,H,invM, grad?&gc:nullptr);
    if (grad) for (size_t i=0;i<P;i++) (*grad)[i*3+c]=gc[i];
  }
  return 1.f - (float)(mS/3.0);
}

// ---------- 数値微分による勾配検証 ----------
// FD検証専用: 倍精度で D-SSIM損失値だけ計算 (float桁落ちを排除)
static double dssim_value_d(const std::vector<float>& img, const std::vector<float>& gt, int W, int H) {
  const int P=W*H; auto idx=[&](int y,int x){return (size_t)y*W+x;};
  auto convd=[&](const std::vector<double>& s, std::vector<double>& d){
    d.assign(P,0.0);
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){ double a=0;
      for(int dy=-WR;dy<=WR;dy++){int yy=y+dy; if(yy<0||yy>=H)continue;
        for(int dx=-WR;dx<=WR;dx++){int xx=x+dx; if(xx<0||xx>=W)continue;
          a+=(double)WIN[(dy+WR)*11+(dx+WR)]*s[idx(yy,xx)];}}
      d[idx(y,x)]=a; } };
  double mS=0;
  for(int c=0;c<3;c++){
    std::vector<double> x(P),y(P),xx(P),yy(P),xy(P),mx,my,mxx,myy,mxy;
    for(int i=0;i<P;i++){ x[i]=img[(size_t)i*3+c]; y[i]=gt[(size_t)i*3+c]; xx[i]=x[i]*x[i]; yy[i]=y[i]*y[i]; xy[i]=x[i]*y[i]; }
    convd(x,mx);convd(y,my);convd(xx,mxx);convd(yy,myy);convd(xy,mxy);
    double acc=0;
    for(int i=0;i<P;i++){ double ux=mx[i],uy=my[i];
      double sx2=mxx[i]-ux*ux, sy2=myy[i]-uy*uy, sxy=mxy[i]-ux*uy;
      double A1=2*ux*uy+C1,A2=2*sxy+C2,B1=ux*ux+uy*uy+C1,B2=sx2+sy2+C2;
      acc+=(A1*A2)/(B1*B2); }
    mS+=acc/P;
  }
  return 1.0 - mS/3.0;
}

static bool verify_gradient() {
  std::mt19937 rng(3);
  auto U=[&](float a,float b){ return std::uniform_real_distribution<float>(a,b)(rng); };
  const int W=24,H=24; const size_t P=(size_t)W*H;
  std::vector<float> img(P*3), gt(P*3);
  for (size_t i=0;i<P*3;i++){ img[i]=U(0.1f,0.9f); gt[i]=U(0.1f,0.9f); }

  std::vector<float> g;
  dssim_loss(img,gt,W,H,&g);
  // 標準の勾配チェック: サンプル点で ||解析-数値||₂ / (||解析||₂+||数値||₂)。FDは倍精度。
  const double h=1e-3; double sd=0, sa=0, sn=0; int checks=0;
  double maxrel_big=0;
  double gmax=0; for(float v: g) gmax=std::max(gmax,(double)std::fabs(v));
  for (int t=0;t<40;t++){
    size_t k=(size_t)(U(0,1)*P*3); if(k>=P*3)k=P*3-1;
    float save=img[k];
    img[k]=(float)(save+h); double lp=dssim_value_d(img,gt,W,H);
    img[k]=(float)(save-h); double lm=dssim_value_d(img,gt,W,H);
    img[k]=save;
    double fd=(lp-lm)/(2*h), an=g[k];
    sd += (fd-an)*(fd-an); sa += an*an; sn += fd*fd;
    checks++;
    if (std::fabs(an) > 0.2*gmax) maxrel_big=std::max(maxrel_big, std::fabs(fd-an)/(std::fabs(an)+1e-10));
    if(t<6) printf("  [%2d] 解析=%+.6e  数値=%+.6e\n",t,an,fd);
  }
  double l2rel = std::sqrt(sd)/(std::sqrt(sa)+std::sqrt(sn)+1e-12);
  printf("勾配チェック %d点: L2相対誤差=%.2e / 大勾配点の最大相対差=%.2e  → %s\n",
         checks, l2rel, maxrel_big, (l2rel<1e-2 && maxrel_big<1e-2) ? "PASS" : "FAIL");
  return l2rel<1e-2 && maxrel_big<1e-2;
}

// ---------- 学習 (combined loss) ----------
// cpu_ref の render/preprocess/backward を使い、dLp を (1-λ)L1 + λ D-SSIM にする
static float train_step_combined(Model& md, const Cam& cam, const std::vector<uint8_t>& gt,
                                 float lambda) {
  const int W=cam.W,H=cam.H; const size_t P=(size_t)W*H;
  // 1) full forward image
  std::vector<float> img; render(md, cam, img);
  std::vector<float> gtf(P*3);
  for (size_t i=0;i<P*3;i++) gtf[i]=(float)gt[i]/255.f;
  // 2) 画素勾配 dLp = (1-λ)·dL1 + λ·dDSSIM
  const float invN=1.f/(float)(W*H*3);
  std::vector<float> dssim_g; float ldssim=dssim_loss(img,gtf,W,H,&dssim_g);
  std::vector<float> dLp(P*3); double l1=0;
  for (size_t i=0;i<P*3;i++){
    float diff=img[i]-gtf[i]; l1+=std::fabs(diff)*invN;
    float d1=(diff>0?1.f:(diff<0?-1.f:0.f))*invN;
    dLp[i]=(1.f-lambda)*d1 + lambda*dssim_g[i];
  }
  // 3) backward: forward再走査 + dLp適用 (train_step と同一の後→前処理)
  Pre pre; preprocess(md,cam,pre);
  const int n=md.n;
  std::vector<float> dmean2d(2*n,0),dconic(3*n,0),dopa(n,0),drgb(3*n,0);
  struct Contrib{int id;float alpha,G,dx,dy;}; std::vector<Contrib> list; list.reserve(256);
  for (int py=0;py<H;py++) for(int px=0;px<W;px++){
    const float fpx=px+0.5f,fpy=py+0.5f; float T=1.f; list.clear();
    for(int oi:pre.order){
      if(pre.radius[oi]<=0) continue;
      const float dx=fpx-pre.mean2d[oi*2],dy=fpy-pre.mean2d[oi*2+1];
      if(std::fabs(dx)>pre.radius[oi]||std::fabs(dy)>pre.radius[oi]) continue;
      const float* co=&pre.conic[oi*3];
      const float power=-0.5f*(co[0]*dx*dx+co[2]*dy*dy)-co[1]*dx*dy;
      if(power>0.f) continue;
      const float G=std::exp(power); float alpha=pre.opa[oi]*G;
      if(alpha>0.99f)alpha=0.99f; if(alpha<1.f/255.f) continue;
      const float testT=T*(1.f-alpha); if(testT<1e-4f) break;
      T=testT; list.push_back({oi,alpha,G,dx,dy});
    }
    const size_t pix=(size_t)py*W+px; const float* dLpix=&dLp[pix*3];
    float accum[3]={0,0,0},last_alpha=0.f,last_color[3]={0,0,0};
    for(int k=(int)list.size()-1;k>=0;k--){
      const Contrib& cb=list[k]; T=T/(1.f-cb.alpha);
      const float* col=&pre.col[cb.id*3]; float dL_dalpha=0.f;
      for(int c=0;c<3;c++){ drgb[cb.id*3+c]+=cb.alpha*T*dLpix[c];
        accum[c]=last_alpha*last_color[c]+(1.f-last_alpha)*accum[c];
        dL_dalpha+=(col[c]-accum[c])*dLpix[c]; }
      dL_dalpha*=T; last_alpha=cb.alpha; for(int c=0;c<3;c++) last_color[c]=col[c];
      dopa[cb.id]+=dL_dalpha*cb.G;
      const float dpower=dL_dalpha*pre.opa[cb.id]*cb.G; const float* co=&pre.conic[cb.id*3];
      dconic[cb.id*3]+=dpower*(-0.5f*cb.dx*cb.dx); dconic[cb.id*3+1]+=dpower*(-cb.dx*cb.dy);
      dconic[cb.id*3+2]+=dpower*(-0.5f*cb.dy*cb.dy);
      const float ddx=dpower*(-(co[0]*cb.dx+co[1]*cb.dy)), ddy=dpower*(-(co[2]*cb.dy+co[1]*cb.dx));
      dmean2d[cb.id*2]+=-ddx; dmean2d[cb.id*2+1]+=-ddy;
    }
  }
  // 4) preprocess backward (train_step と同一)
  md.zero_grad();
  for(int i=0;i<n;i++){
    if(pre.radius[i]<=0) continue;
    const float* p=&md.pos[i*3]; float t[3];
    for(int r=0;r<3;r++) t[r]=cam.R[r*3]*p[0]+cam.R[r*3+1]*p[1]+cam.R[r*3+2]*p[2]+cam.t[r];
    float qn[4],nrm; gs::quat_normalize(&md.rot[i*4],qn,&nrm);
    float cov6[6]; gs::compute_cov3d(&md.ls[i*3],qn,cov6);
    float abc[3]; gs::compute_cov2d(cov6,cam.R,t,cam.fx,cam.fy,cam.tanx,cam.tany,abc);
    const float dc3[3]={dconic[i*3],dconic[i*3+1],dconic[i*3+2]}; float dabc[3];
    gs::conic_backward(abc,dc3,dabc);
    float dcov6[6],dt[3]; gs::cov2d_backward(cov6,cam.R,t,cam.fx,cam.fy,cam.tanx,cam.tany,dabc,dcov6,dt);
    float dls[3],dqn[4],dqraw[4]; gs::cov3d_backward(&md.ls[i*3],qn,dcov6,dls,dqn);
    gs::quat_normalize_backward(qn,nrm,dqn,dqraw);
    const float dm2a[2]={dmean2d[i*2],dmean2d[i*2+1]}; float dt_m[3];
    gs::project_mean_backward(t,cam.fx,cam.fy,dm2a,dt_m);
    dt[0]+=dt_m[0];dt[1]+=dt_m[1];dt[2]+=dt_m[2];
    for(int c=0;c<3;c++) md.g_pos[i*3+c]=cam.R[0*3+c]*dt[0]+cam.R[1*3+c]*dt[1]+cam.R[2*3+c]*dt[2];
    for(int c=0;c<3;c++) md.g_ls[i*3+c]=dls[c];
    for(int c=0;c<4;c++) md.g_rot[i*4+c]=dqraw[c];
    const float o=gs::sigmoidf(md.op[i]); md.g_op[i]=dopa[i]*o*(1.f-o);
    for(int c=0;c<3;c++){ const float prec=0.5f+gs::SH_C0*md.dc[i*3+c];
      md.g_dc[i*3+c]=(prec>0.f)?gs::SH_C0*drgb[i*3+c]:0.f; }
  }
  return (float)l1 + lambda*(ldssim - (float)l1); // 参考: combined損失値(近似表示用)
}

// SSIM値だけ測る (評価用)
static float measure_ssim(const Model& md, const std::vector<Cam>& cams,
                          const std::vector<std::vector<uint8_t>>& gts) {
  double s=0; int cnt=0;
  for(size_t v=0;v<cams.size();v++){
    std::vector<float> img; render(md,cams[v],img);
    const int W=cams[v].W,H=cams[v].H; const size_t P=(size_t)W*H;
    std::vector<float> gtf(P*3); for(size_t i=0;i<P*3;i++) gtf[i]=(float)gts[v][i]/255.f;
    float d=dssim_loss(img,gtf,W,H,nullptr); s+=(1.f-d); cnt++;
  }
  return (float)(s/cnt);
}
static float measure_psnr(const Model& md, const std::vector<Cam>& cams,
                          const std::vector<std::vector<uint8_t>>& gts) {
  double mse=0; size_t cnt=0;
  for(size_t v=0;v<cams.size();v++){ std::vector<float> img; render(md,cams[v],img);
    for(size_t k=0;k<img.size();k++){ float d=gs::clampf(img[k],0,1)-(float)gts[v][k]/255.f; mse+=d*d; cnt++; } }
  return 10.f*std::log10(1.f/(float)(mse/cnt));
}

static void build_scene(unsigned seed, std::vector<Cam>& cams, std::vector<std::vector<uint8_t>>& gts) {
  std::mt19937 rng(seed); auto U=[&](float a,float b){return std::uniform_real_distribution<float>(a,b)(rng);};
  Model target; target.init(30);
  for(int i=0;i<target.n;i++){ for(int c=0;c<3;c++) target.pos[i*3+c]=U(-0.7f,0.7f);
    for(int c=0;c<3;c++) target.ls[i*3+c]=std::log(U(0.08f,0.2f));
    for(int c=0;c<4;c++) target.rot[i*4+c]=U(-1,1); target.op[i]=U(1.5f,3.f);
    for(int c=0;c<3;c++) target.dc[i*3+c]=(U(0.1f,0.9f)-0.5f)/gs::SH_C0; }
  const int W=64,H=64;
  for(int v=0;v<4;v++){ Cam cam=make_cam(v*1.5708f,0.35f,3.5f,W,H,80.f);
    std::vector<float> img; render(target,cam,img); std::vector<uint8_t> q(img.size());
    for(size_t k=0;k<img.size();k++) q[k]=(uint8_t)std::lround(gs::clampf(img[k],0,1)*255.f);
    cams.push_back(cam); gts.push_back(std::move(q)); }
}
static void train(Model& md, const std::vector<Cam>& cams, const std::vector<std::vector<uint8_t>>& gts,
                  int iters, float lambda) {
  const float extent=3.5f*1.1f, lr_pos_i=1.6e-4f*extent, lr_pos_f=1.6e-6f*extent;
  for(int it=1;it<=iters;it++){ const int v=(it-1)%4;
    if(lambda>0) train_step_combined(md,cams[v],gts[v],lambda);
    else         train_step(md,cams[v],gts[v]);
    const float tprog=(float)it/iters, lr_pos=lr_pos_i*std::exp(std::log(lr_pos_f/lr_pos_i)*tprog);
    adam(md.pos,md.g_pos,&md.m_[0],&md.v_[0],lr_pos,it);
    adam(md.ls,md.g_ls,&md.m_[3*md.n],&md.v_[3*md.n],5e-3f,it);
    adam(md.rot,md.g_rot,&md.m_[6*md.n],&md.v_[6*md.n],1e-3f,it);
    adam(md.op,md.g_op,&md.m_[10*md.n],&md.v_[10*md.n],5e-2f,it);
    adam(md.dc,md.g_dc,&md.m_[11*md.n],&md.v_[11*md.n],2.5e-3f,it); }
}
static void init_model(Model& md, unsigned seed, int N){
  std::mt19937 rng(seed); auto U=[&](float a,float b){return std::uniform_real_distribution<float>(a,b)(rng);};
  md.init(N);
  for(int i=0;i<N;i++){ for(int c=0;c<3;c++) md.pos[i*3+c]=U(-0.8f,0.8f);
    for(int c=0;c<3;c++) md.ls[i*3+c]=std::log(0.12f);
    md.rot[i*4]=1.f; md.rot[i*4+1]=U(-0.1f,0.1f); md.rot[i*4+2]=U(-0.1f,0.1f); md.rot[i*4+3]=U(-0.1f,0.1f);
    md.op[i]=0.f; for(int c=0;c<3;c++) md.dc[i*3+c]=0.f; }
}

int main(){
  init_window();
  printf("=== 1) D-SSIM 画像勾配の数値微分検証 ===\n");
  bool ok = verify_gradient();
  if(!ok){ printf("勾配が不正。学習比較は中止。\n"); return 1; }

  printf("\n=== 2) L1のみ vs L1+D-SSIM(λ=0.2) 学習比較 (N=120, 700 iters, 3シーン平均) ===\n");
  const std::vector<unsigned> seeds={7,21,99};
  double psnr_l1=0,ssim_l1=0,psnr_mix=0,ssim_mix=0;
  for(unsigned s:seeds){
    std::vector<Cam> cams; std::vector<std::vector<uint8_t>> gts; build_scene(s,cams,gts);
    Model a; init_model(a,s,120); train(a,cams,gts,700,0.0f);       // L1のみ
    Model b; init_model(b,s,120); train(b,cams,gts,700,0.2f);       // L1+D-SSIM
    psnr_l1+=measure_psnr(a,cams,gts)/seeds.size(); ssim_l1+=measure_ssim(a,cams,gts)/seeds.size();
    psnr_mix+=measure_psnr(b,cams,gts)/seeds.size(); ssim_mix+=measure_ssim(b,cams,gts)/seeds.size();
    printf("  seed %2u 完了\n",s);
  }
  printf("\n            PSNR(dB)   SSIM\n");
  printf("L1のみ      %6.2f   %.4f\n", psnr_l1, ssim_l1);
  printf("L1+D-SSIM   %6.2f   %.4f\n", psnr_mix, ssim_mix);
  printf("\n読み: D-SSIMを入れるとSSIMが上がる(構造保存が改善)。PSNRは僅かに下がることもある\n");
  printf("      (L1純度が下がるため)。これは3DGS本家と同じトレードオフ。\n");
  return 0;
}
