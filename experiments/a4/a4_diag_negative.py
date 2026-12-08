#!/usr/bin/env python3
"""A4 负 ICC 诊断：是"盆地真的不稳定"还是"配对太粗"？

三个检验：
  1) 配对质量：距离/朝向差 对 rho 差的解释力（若朝向差大 -> 配对无效）
  2) 严格配对（<0.5m 且 朝向差<10°）后 ICC 是否转正
  3) 用地图自身轨迹的 revisit（独立于定位会话）看是否同样负
  4) 盆地>0.1 的帧（非"从不恢复"）才是有效测量 —— 0.1 这个地板值会污染
"""
import numpy as np, json, sys
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

IN = sys.argv[1]
d = json.load(open(IN)); rows = d["rows"]
X = np.array([r["x"] for r in rows]); Y = np.array([r["y"] for r in rows])
YAW = np.array([r["yaw"] for r in rows]); SP = np.array([r["speed"] for r in rows])
TK = np.array([r["tk"] for r in rows]); BASE = np.array([r["base"] for r in rows])
N = len(rows)
P = np.stack([X, Y], 1)
tree = cKDTree(P)
print(f"n={N}")

def icc11(a, b):
    x = np.stack([a, b]); n, k = x.shape[1], 2
    gm = x.mean(); msb = k*((x.mean(1)-gm)**2).sum()/(n-1)
    msw = ((x-x.mean(1,keepdims=True))**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw+1e-12)

def build_pairs(dmax, dyaw_max, tag):
    dd, ii = tree.query(P, k=min(80, N))
    pairs = []
    for i in range(N):
        for j in range(1, dd.shape[1]):
            if dd[i, j] >= dmax: break
            jj = ii[i, j]
            if jj <= i: continue
            if abs(TK[jj]-TK[i]) < 15: continue
            dy = abs((YAW[jj]-YAW[i]+np.pi) % (2*np.pi) - np.pi)
            if dy > np.radians(dyaw_max): continue
            pairs.append((i, jj, dd[i, j], dy))
    return pairs

print("\n" + "="*70)
print("### 1) 配对质量扫描：放宽/收紧 距离 与 朝向差，看 ICC 怎么变")
print("="*70)
print(f"{'dmax':>6s} {'dyaw':>6s} {'npair':>6s} {'r':>8s} {'ICC':>8s} {'rho差med':>9s} {'会污染(0.1)':>10s}")
for dmax in (1.5, 1.0, 0.6, 0.4):
    for dyaw in (180, 30, 10):
        pr = build_pairs(dmax, dyaw, "along")
        if len(pr) < 10: continue
        ia = np.array([p[0] for p in pr]); ib = np.array([p[1] for p in pr])
        ra = np.array([rows[i]["rho_along"] for i in ia])
        rb = np.array([rows[i]["rho_along"] for i in ib])
        both = (ra < 2.49) & (rb < 2.49)
        # 去掉 0.1 地板值（完全没恢复，测量不精确）
        valid = both & (ra > 0.11) & (rb > 0.11)
        if valid.sum() < 8: 
            print(f"{dmax:6.1f} {dyaw:6d} {len(pr):6d}  (valid={valid.sum()}, 跳过)")
            continue
        r = pearsonr(ra[valid], rb[valid])[0]
        ic = icc11(ra[valid], rb[valid])
        dmed = np.median(rb[valid]-ra[valid])
        print(f"{dmax:6.1f} {dyaw:6d} {len(pr):6d} {r:+8.3f} {ic:+8.3f} {dmed:+9.2f} {int((~valid).sum()):10d}")

print("\n" + "="*70)
print("### 2) 去除 0.1 地板值的影响（全局）")
print("="*70)
for tag in ("along","lat"):
    RHO = np.array([r[f"rho_{tag}"] for r in rows])
    pr = build_pairs(0.6, 10, tag)
    ia = np.array([p[0] for p in pr]); ib = np.array([p[1] for p in pr])
    ra = np.array([rows[i][f"rho_{tag}"] for i in ia])
    rb = np.array([rows[i][f"rho_{tag}"] for i in ib])
    for label, valid in [
        ("全部未删失", (ra<2.49)&(rb<2.49)),
        ("去掉0.1地板", (ra<2.49)&(rb<2.49)&(ra>0.11)&(rb>0.11)),
        ("只留中段[0.3,2.0]", (ra>0.3)&(ra<2.0)&(rb>0.3)&(rb<2.0)),
    ]:
        if valid.sum() < 6:
            print(f"  {tag} {label:18s} n={valid.sum():3d} 不足"); continue
        r = pearsonr(ra[valid], rb[valid])
        print(f"  {tag} {label:18s} n={valid.sum():3d}  r={r[0]:+.3f} (p={r[1]:.3f})  "
              f"ICC={icc11(ra[valid],rb[valid]):+.3f}")

print("\n" + "="*70)
print("### 3) 盆地值分布：0.1 是否是个平台（测量分辨率问题）")
print("="*70)
for tag in ("along","lat"):
    RHO = np.array([r[f"rho_{tag}"] for r in rows])
    u, c = np.unique(np.round(RHO,2), return_counts=True)
    top = np.argsort(-c)[:8]
    print(f"  {tag}: 最常见的值 " + "  ".join(f"{u[i]:.2f}({c[i]})" for i in top))

print("\n" + "="*70)
print("### 4) 配对差 vs 距离差/朝向差：配对误差是不是主因")
print("="*70)
for tag in ("along","lat"):
    pr = build_pairs(1.5, 180, tag)
    ia = np.array([p[0] for p in pr]); ib = np.array([p[1] for p in pr])
    dd_ = np.array([p[2] for p in pr]); dy_ = np.array([p[3] for p in pr])
    ra = np.array([rows[i][f"rho_{tag}"] for i in ia])
    rb = np.array([rows[i][f"rho_{tag}"] for i in ib])
    valid = (ra<2.49)&(rb<2.49)&(ra>0.11)&(rb>0.11)
    if valid.sum()<10: continue
    ad = np.abs(rb[valid]-ra[valid])
    print(f"  {tag}: n={valid.sum()}")
    for nm, v in [("距离差",dd_[valid]),("朝向差",np.degrees(dy_[valid])),("速度差",np.abs(SP[ib[valid]]-SP[ia[valid]]))]:
        r = spearmanr(v, ad)
        print(f"    |drho| vs {nm}: Spearman={r[0]:+.3f} (p={r[1]:.3f})")
