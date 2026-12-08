#!/usr/bin/env python3
"""A4 分析（会话内）：盆地半径是地点属性还是时刻属性？

输入: a4_insession.py 产出的 json（含 x/y/yaw/speed/rho_along/rho_lat）
输出:
  1) 全局 rho 分位数（BCR 的 K 需要这个）
  2) revisit 配对：同地点(<dmax)、间隔>=gap 的帧对，rho 的一致性
  3) 方差分解：位置 vs 速度 vs 残差，谁解释盆地
  4) 若位置稳定 -> 打印"盆地场"可复用的定量结论

用法: a4_analysis.py IN_JSON [DMAX] [GAP]
"""
import numpy as np, json, sys
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, pearsonr

IN = sys.argv[1] if len(sys.argv) > 1 else "a4_insession.json"
DMAX = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
GAP  = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0

d = json.load(open(IN))
rows = d["rows"]
X = np.array([r["x"] for r in rows]); Y = np.array([r["y"] for r in rows])
YAW = np.array([r["yaw"] for r in rows]); SP = np.array([r["speed"] for r in rows])
TK = np.array([r["tk"] for r in rows]); BASE = np.array([r["base"] for r in rows])
N = len(rows)
print(f"{IN}: n={N}  base med={np.median(BASE):.4f} p90={np.percentile(BASE,90):.4f}")
print(f"  轨迹 x[{X.min():.0f},{X.max():.0f}] y[{Y.min():.0f},{Y.max():.0f}]  "
      f"速度 med={np.median(SP):.2f} p90={np.percentile(SP,90):.2f} max={SP.max():.1f}")

def icc11(a, b):
    """ICC(1,1)：每【配对】的均值，不要写成 x.mean(1)（那是每行/每测量的均值）。
    等方差时 ICC == Pearson r；两者不一致即 bug。"""
    x = np.stack([a, b], 1); n, k = x.shape
    gm = x.mean(); row = x.mean(1)
    msb = k*((row-gm)**2).sum()/(n-1)
    msw = ((x-row[:, None])**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw+1e-12)

def benign(rho):
    """右删失 -> 保守地保留：删失帧参与分位数但不进配对（不知道真值）。"""
    return rho < 2.49

for tag in ("along","lat"):
    RHO = np.array([r[f"rho_{tag}"] for r in rows])
    print(f"\n{'='*66}\n### rho_{tag}\n{'='*66}")
    qs = [5,10,25,50,75,90,95]
    print("全局分位数: " + "  ".join(f"q{q}={np.percentile(RHO,q):.2f}" for q in qs))
    print(f"  删失(>=2.49): {(RHO>=2.49).sum()} / {N} = {(RHO>=2.49).mean()*100:.1f}%")

    # ---- revisit 配对 ----
    P = np.stack([X,Y],1)
    tree = cKDTree(P)
    kq = min(60, N)
    dd, ii = tree.query(P, k=kq)
    pairs = []
    for i in range(N):
        for j in range(1, kq):
            jj = ii[i,j]
            if jj <= i: continue
            if dd[i,j] >= DMAX: break          # 已排序
            if abs(TK[jj]-TK[i]) < GAP: continue
            pairs.append((i,jj,dd[i,j]))
    if not pairs:
        print(f"  无 revisit 配对 (DMAX={DMAX}m, GAP={GAP}s)")
        continue
    ia = np.array([p[0] for p in pairs]); ib = np.array([p[1] for p in pairs])
    pd = np.array([p[2] for p in pairs])
    ra, rb = RHO[ia], RHO[ib]

    print(f"  revisit 配对: {len(pairs)} 对  (距离 med={np.median(pd):.2f}m  "
          f"时间间隔 med={np.median(np.abs(TK[ib]-TK[ia])):.0f}s)")
    print(f"  配对速度差 med={np.median(np.abs(SP[ib]-SP[ia])):.2f} m/s")

    both = benign(ra) & benign(rb)
    print(f"  双未删失: {both.sum()} ({both.mean()*100:.0f}%)")
    if both.sum() >= 8:
        diff = rb[both]-ra[both]
        print(f"    rho A med={np.median(ra[both]):.2f}  B med={np.median(rb[both]):.2f}")
        print(f"    配对差 med={np.median(diff):+.2f}m  MAD={np.median(np.abs(diff)):.2f}m  "
              f"|d|<0.3:{(np.abs(diff)<0.3).mean()*100:.0f}%  |d|<0.5:{(np.abs(diff)<0.5).mean()*100:.0f}%")
        pr = pearsonr(ra[both], rb[both]); ps = spearmanr(ra[both], rb[both])
        print(f"    Pearson r={pr[0]:+.3f} (p={pr[1]:.4f})  Spearman={ps[0]:+.3f} (p={ps[1]:.4f})")
        print(f"    ICC(1,1)={icc11(ra[both], rb[both]):+.3f}   "
              f"(1=完全可复用, 0=不可复用)")

        # ---- 位置 vs 速度：谁预测谁 ----
        # 位置效应：配对内的 rho 是否同向变化 > 速度效应
        d_rho = rb[both]-ra[both]
        d_sp  = np.abs(SP[ib[both]]-SP[ia[both]])
        if d_sp.std() > 1e-6:
            r_sp = spearmanr(d_sp, np.abs(d_rho))
            print(f"    配对|d_rho| 与 |d_speed| 的 Spearman={r_sp[0]:+.3f} (p={r_sp[1]:.3f})"
                  f"  -> 若显著，速度是混杂")

    # ---- 简单的方差分解：按位置分箱 ----
    # 1.5m 网格分箱，看箱内 vs 箱间方差
    key = np.stack([np.floor(X/DMAX), np.floor(Y/DMAX)],1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    multi = cnt[inv] >= 3
    if multi.sum() >= 20:
        vals = RHO[multi]; groups = inv[multi]
        gm = vals.mean()
        # 组间
        ssb = sum((vals[groups==g].mean()-gm)**2 * (groups==g).sum() for g in np.unique(groups))
        sst = ((vals-gm)**2).sum()
        print(f"  位置分箱({DMAX}m, >=3帧/箱): {multi.sum()} 帧 / {len(np.unique(groups))} 箱")
        print(f"    位置解释的方差 = {ssb/sst*100:.1f}%   剩余(时刻/随机) = {(1-ssb/sst)*100:.1f}%")
        rho_sp_all = spearmanr(SP, RHO)
        print(f"    全局 speed vs rho Spearman={rho_sp_all[0]:+.3f} (p={rho_sp_all[1]:.2e})")

# ---- 给 BCR 的 K ----
print(f"\n{'='*66}\n### BCR 种子数输入\n{'='*66}")
for tag in ("along","lat"):
    RHO = np.array([r[f"rho_{tag}"] for r in rows])
    q10 = np.percentile(RHO,10)
    print(f"rho_{tag}: q10={q10:.2f}m  q25={np.percentile(RHO,25):.2f}  "
          f"q50={np.median(RHO):.2f}  -> eta=0.5 时 K=ceil(v*dt/(0.5*q10))")
    for v in (5,10,20,30):
        for dls in (0.05,0.1,0.2):
            K = int(np.ceil(v*dls/(0.5*q10)))
            print(f"    v={v:2d} dt={dls*1000:.0f}ms -> 位移 {v*dls:.2f}m -> K={K}")
