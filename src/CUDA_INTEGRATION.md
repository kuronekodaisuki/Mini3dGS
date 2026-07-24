# 方針A 枝刈りの CUDA 組み込み手順

CPU参照(`test_prune_cpu.cpp`)で検証したロジックを、実機の `rasterizer.cu` / `main.cpp` に落とす手順。
**変更は最小限**で、既存カーネルの数式は一切いじらない。

> この環境ではGPUが無く未コンパイル。数式・アルゴリズムはCPU参照で検証済みだが、
> 実機初回ビルドは各自の環境で。エラーが出たら報告を。

---

## 追加バッファ (GpuTrainer::Impl)

```cpp
float* fisher_acc = nullptr;   // n:  Σ_view (dL/dopacity)^2
int*   hits       = nullptr;   // n:  Σ_view 塗った画素数 (significance用)
```
`ensure_capacity` で `cudaMalloc`、`free_gauss_buffers` で解放。スコアパス開始時に `cudaMemset(...,0,...)`。

---

## Fisher感度 (backwardを再利用。カーネル改変ゼロ)

`render_backward_kernel` は 297行で `atomicAdd(&dopa[s_id[j]], dL_dalpha * G)` を実行する。
**1視点のbackward完了後、`dopa[i]` はその視点の Σ_pixels dL/dopacity** になっている。これを二乗加算するだけ。

小カーネルを1つ追加:
```cpp
__global__ void fisher_accum_kernel(int n, const float* __restrict__ dopa, float* fisher_acc) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) fisher_acc[i] += dopa[i]*dopa[i];   // 視点間で経験Fisher
}
```

スコアパス (Adam更新なし、全学習視点を1周):
```cpp
void GpuTrainer::accumulate_fisher(const std::vector<Camera>& cams,
                                   const std::vector<std::vector<uint8_t>>& gts) {
    auto& I = *impl_;
    cudaMemset(I.fisher_acc, 0, n_*sizeof(float));
    for (size_t v = 0; v < cams.size(); v++) {
        // 既存の1イテレーション backward を Adam直前まで実行:
        //   preprocess → render_forward → loss_grad → render_backward
        //   (dopa が埋まる。preprocess_backward と adam は呼ばない)
        run_backward_upto_dopa(cams[v], gts[v]);          // ← train() から切り出す
        fisher_accum_kernel<<<(n_+255)/256,256>>>((int)n_, I.dopa, I.fisher_acc);
    }
}
```
`train()` の中で `render_backward_kernel` を呼んでいる箇所(620行付近)までを
`run_backward_upto_dopa` として切り出せばよい。`I.dopa` は render_backward が書く中間バッファ名に合わせる。

最終スコア (host側、下記 prune 前に計算):
```cpp
score_fisher[i] = opacity_i * opacity_i * fisher_acc[i];   // ΔL ≈ ½ H α²
//   opacity_i = sigmoid(op[i])
```

---

## significance (forwardに1行)

`render_forward_kernel` の寄与確定点(184行 `T = testT; last_contributor = contributor;` の直後)に、
その gaussian のグローバルid(`s_id[j]` に相当。forwardで共有メモリに載せているid配列)で1行:
```cpp
        atomicAdd(&hits[gid], 1);   // gid = このgaussianのグローバルindex
```
> forwardが現状idを共有メモリに載せていなければ、backward同様 `s_id[]` を1つ足す。
> `hits` はカーネル引数に追加(renderとforwardのラッパ両方)。

スコアパス (forwardのみ、全視点):
```cpp
void GpuTrainer::accumulate_hits(const std::vector<Camera>& cams) {
    cudaMemset(impl_->hits, 0, n_*sizeof(int));
    std::vector<uint8_t> dummy;
    for (auto& cam : cams) render(cam, dummy);   // hits が積算される
}
```
最終スコア (host側):
```cpp
float vol = expf(ls[3i])*expf(ls[3i+1])*expf(ls[3i+2]);
score_signif[i] = opacity_i * hits[i] * cbrtf(fmaxf(vol,1e-12f));
```

---

## 一括刈り + compact + fine-tune (host, main.cpp)

```cpp
// 1) スコア算出
trainer.accumulate_fisher(cams, gts);   // または accumulate_hits(cams)
trainer.download(host);                 // pos/ls/rot/op/dc と fisher_acc|hits を取得
std::vector<float> score(host.n);
for (size_t i=0;i<host.n;i++) {
    float opa = 1.f/(1.f+expf(-host.opacity[i]));
    // Fisher:
    score[i] = opa*opa*fisher_acc_host[i];
    // significance を使うなら:
    // float vol=expf(host.log_scale[3i])*expf(host.log_scale[3i+1])*expf(host.log_scale[3i+2]);
    // score[i]=opa*hits_host[i]*cbrtf(fmaxf(vol,1e-12f));
}

// 2) 上位 keep 個を選ぶ
int keep = (int)lround(host.n * keep_ratio);
std::vector<int> idx(host.n); std::iota(idx.begin(),idx.end(),0);
std::partial_sort(idx.begin(), idx.begin()+keep, idx.end(),
                  [&](int a,int b){ return score[a] > score[b]; });
idx.resize(keep); std::sort(idx.begin(), idx.end());

// 3) HostModel を compact (Adam状態は空にして再初期化=ゼロ)
HostModel pruned; pruned.resize(keep);
for (int j=0;j<keep;j++){ int i=idx[j];
    for(int c=0;c<3;c++) pruned.pos[3j+c]=host.pos[3i+c];
    for(int c=0;c<3;c++) pruned.log_scale[3j+c]=host.log_scale[3i+c];
    for(int c=0;c<4;c++) pruned.rot[4j+c]=host.rot[4i+c];
    pruned.opacity[j]=host.opacity[i];
    for(int c=0;c<3;c++) pruned.f_dc[3j+c]=host.f_dc[3i+c];
}
// m_*/v_* は空のまま → upload時に0初期化される

// 4) 再アップロードして fine-tune
trainer.upload(pruned);
for (int it=1; it<=FT_ITERS; it++) trainer.train(cams[(it-1)%cams.size()], gts[...], it);
trainer.download(pruned);
save_ply(pruned, "pruned.ply");
```

---

## CPU参照で観測された効果 (3シーン平均, N=160)

| keep | Fisher(刈→FT) | significance(刈→FT) | opacity | random |
|-----:|:---:|:---:|:---:|:---:|
| 60% | 30.89→32.87 | 30.93→32.98 | 30.93→32.96 | 20.83→27.41 |
| 40% | 30.74→32.71 | 30.77→32.69 | 30.80→32.73 | 18.19→24.89 |
| 25% | 27.66→30.94 | 28.65→31.29 | 28.40→31.21 | 15.94→22.60 |
| 15% | 23.14→28.58 | 23.46→27.36 | 22.93→27.87 | 14.83→21.25 |

- **感度スコアは random を圧倒**（40%keepで刈直後 30.8 vs 18.2 dB）。方針Aは有効。
- Fisher と significance は中程度圧縮まで**ほぼ同等**。significance は forward のみで**より軽い**。
- 極端圧縮(15%)では傾向が割れる（刈直後は significance 有利、FT回復は Fisher 有利）。
  → まず **significance（安価）** で回し、限界圧縮を狙うとき Fisher も試す、が実務的。
- opacity 単独も合成シーンでは健闘（学習済み不透明度が重要度をよく符号化するため）。
  実データでは感度スコアが opacity をより明確に上回る傾向。

> 注: FT後が基準(30.94)を超えるのは、基準モデルが700iterで未収束なため。
> 「枝刈りで画質が上がる」のではなく、prune+FT が継続学習+正則化として働いた結果。
