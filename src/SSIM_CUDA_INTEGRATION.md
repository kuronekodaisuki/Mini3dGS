# D-SSIM 損失の CUDA 組み込み手順

`L = (1-λ)·L1 + λ·(1 - SSIM)`（λ=0.2）を実機 `rasterizer.cu` に入れる手順。
数式は CPU 参照 `test_ssim_cpu.cpp` で**数値微分と機械精度一致（L2相対誤差 5.3e-6）を確認済み**。
GPU未コンパイルのため初回ビルドは各自環境で。

## 全体像

現状の train() は `render_forward → loss_grad_kernel(dLp=dL1) → render_backward` の順。
ここに **render_forward 後・render_backward 前**で D-SSIM 勾配を作り、dLp を合成する:

```
render_forward  →  out_color (W*H*3)
        │
        ├─ loss_grad_kernel      : dLp ← (1-λ)·sign(x-y)/N
        └─ dssim_grad(out_color, gt) : dLp += λ·(dDSSIM/dx)
        ▼
render_backward (dLp をそのまま消費、無改造)
```

11×11 ガウス窓は**分離可能** W(dx,dy)=g(dx)g(dy) なので、2D畳み込みは水平11タップ→垂直11タップの2パスで済む。

## 定数・スクラッチ

```cpp
__constant__ float W1D[11];        // 1Dガウス(sigma=1.5, 総和1)
// ホスト初期化 (一度だけ):
void init_ssim_window() {
  float w[11], s=0; const float sig=1.5f;
  for(int i=0;i<11;i++){ float d=i-5; w[i]=expf(-d*d/(2*sig*sig)); s+=w[i]; }
  for(int i=0;i<11;i++) w[i]/=s;
  cudaMemcpyToSymbol(W1D, w, sizeof(w));
}
```
`ensure_image(W,H)` で以下を W*H で確保(チャンネルごとに使い回すので1面ずつでOK、計~12面):
`s_x,s_y,s_xx,s_yy,s_xy,  mx,my,mxx,myy,mxy,  Gmu,Gvx,GvxMu,Gxy,GxyMu, tmp` と `T1..T5`。
（実装では平面を再利用してバッファ数を削減可）

## 分離可能畳み込み (ゼロ埋め)

```cpp
__global__ void conv_h(const float* src, float* dst, int W, int H) {
  int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=W||y>=H) return;
  float a=0;
  #pragma unroll
  for(int k=-5;k<=5;k++){ int xx=x+k; if(xx<0||xx>=W) continue; a+=W1D[k+5]*src[y*W+xx]; }
  dst[y*W+x]=a;
}
__global__ void conv_v(const float* src, float* dst, int W, int H) {
  int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=W||y>=H) return;
  float a=0;
  #pragma unroll
  for(int k=-5;k<=5;k++){ int yy=y+k; if(yy<0||yy>=H) continue; a+=W1D[k+5]*src[yy*W+x]; }
  dst[y*W+x]=a;
}
// conv2d(src)→dst :  conv_h(src,tmp); conv_v(tmp,dst);
```

## 統計とGマップ、合成 (CPU参照 ssim_channel と同一式)

```cpp
// 1チャンネル分を平面に取り出す (out_color/gt はインタリーブ)
__global__ void extract_ch(const float* img, const uint8_t* gt, int c, int WH,
                           float* x, float* y, float* xx, float* yy, float* xy){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=WH) return;
  float xv=img[i*3+c], yv=gt[i*3+c]/255.f;
  x[i]=xv; y[i]=yv; xx[i]=xv*xv; yy[i]=yv*yv; xy[i]=xv*yv;
}

// μ群からGマップ5枚を作る (A1,A2,B1,B2 → Gmu,Gvx,GvxMu,Gxy,GxyMu)
__global__ void ssim_gmaps(const float* mx,const float* my,const float* mxx,
                           const float* myy,const float* mxy, int WH,
                           float* Gmu,float* Gvx,float* GvxMu,float* Gxy,float* GxyMu){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=WH) return;
  const float C1=0.01f*0.01f, C2=0.03f*0.03f;
  float ux=mx[i],uy=my[i];
  float sx2=mxx[i]-ux*ux, sy2=myy[i]-uy*uy, sxy=mxy[i]-ux*uy;
  float A1=2*ux*uy+C1, A2=2*sxy+C2, B1=ux*ux+uy*uy+C1, B2=sx2+sy2+C2;
  Gmu[i]  = 2.f*(uy*A2*B1 - ux*A1*A2)/(B1*B1*B2);
  Gvx[i]  = -A1*A2/(B1*B2*B2);
  Gxy[i]  = 2.f*A1/(B1*B2);
  GvxMu[i]= Gvx[i]*ux;
  GxyMu[i]= Gxy[i]*uy;
}

// T1..T5 (Gマップを畳み込んだもの) と x,y から dLp に λ寄与を加算
__global__ void ssim_combine(const float* x,const float* y,
                             const float* T1,const float* T2,const float* T3,
                             const float* T4,const float* T5,
                             int c, int WH, float invM, float lambda, float* dLp){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=WH) return;
  float grad = -invM*( T1[i] + 2.f*x[i]*T2[i] - 2.f*T3[i] + y[i]*T4[i] - T5[i] );
  dLp[i*3+c] += lambda*grad;                 // ← loss_grad_kernel が入れた (1-λ)L1 に加算
}
```

## L1側の係数調整

`loss_grad_kernel` が入れる dL1 を (1-λ) 倍にする。既存カーネルに引数 `scale` を足すか、
呼び出し後に dLp を (1-λ) 倍する小カーネルを挟む。CPU参照では:
```
dLp[i] = (1-λ)·sign(x-y)/N  +  λ·(dDSSIM/dx)
```
invM = 1/(W*H*3)（L1のNと同じ）。両項を同じ正規化に揃えること。

## train() への配線 (擬似)

```cpp
dim3 b2(16,16), g2((W+15)/16,(H+15)/16);
int WH=W*H, thr=256, blk=(WH+thr-1)/thr;

render_forward(...);                                  // out_color を埋める
loss_grad_kernel<<<...>>>(..., 1.f-lambda);           // dLp = (1-λ)L1  (scale引数を追加)

for (int c=0;c<3;c++){                                 // D-SSIM を3チャンネル分
  extract_ch<<<blk,thr>>>(out_color, gt_u8, c, WH, s_x,s_y,s_xx,s_yy,s_xy);
  auto CONV=[&](float* src,float* dst){ conv_h<<<g2,b2>>>(src,tmp,W,H); conv_v<<<g2,b2>>>(tmp,dst,W,H); };
  CONV(s_x,mx); CONV(s_y,my); CONV(s_xx,mxx); CONV(s_yy,myy); CONV(s_xy,mxy);
  ssim_gmaps<<<blk,thr>>>(mx,my,mxx,myy,mxy, WH, Gmu,Gvx,GvxMu,Gxy,GxyMu);
  CONV(Gmu,T1); CONV(Gvx,T2); CONV(GvxMu,T3); CONV(Gxy,T4); CONV(GxyMu,T5);
  ssim_combine<<<blk,thr>>>(s_x,s_y,T1,T2,T3,T4,T5, c, WH, 1.f/(W*H*3), lambda, dLp);
}

render_backward(...);                                 // dLp を消費 (無改造)
```

## 最適化メモ

- **GT側の conv (my,myy) は視点ごとに一定**なので、初回だけ計算してキャッシュ可。毎ステップ5→3 convに減る。
- 平面バッファは使い回して確保数を削減（mx→T群は同時には要らない）。
- 画像が小さい(タイル)ならSSIMの寄与は数%程度の追加コスト。ボトルネックにはなりにくい。

## CPU参照で確認済みの効果 (3シーン平均, N=120, 700 iters)

| 損失 | PSNR(dB) | SSIM |
|---|---:|---:|
| L1のみ | 32.31 | 0.9605 |
| L1+D-SSIM(λ=0.2) | 32.94 | 0.9695 |

- D-SSIM勾配は数値微分と **L2相対誤差 5.3e-6** で一致（`test_ssim_cpu.cpp` で再現可能）。
- SSIMが明確に改善。PSNRは本ケースでは上昇したが、実データでは僅かに下がることもある(L1純度低下)。
  λで L1↔構造保存 のバランスを調整。本家3DGSは λ=0.2。
