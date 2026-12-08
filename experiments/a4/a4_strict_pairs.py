#!/usr/bin/env python3
"""A4 严格复核：排除"非独立配对 + 地板值"制造的假负相关。

之前 a4_analysis 的 82 对不是独立的：同一帧可出现在多对里；
且 rho=0.1（从不恢复）的帧会被反复配对，能把极端负偏差配给正常帧，
从而【人为制造负相关】。

本脚本用：
  1) 互斥配对（贪心，每帧最多用一次）
  2) 距离阈值扫描 0.3/0.5/0.8/1.2/1.5
  3) 分别统计：全部 / 去地板(>0.11) / 去删失(<2.49) / 中段[0.3,2.0]
  4) 也做"按朝向差<10°"的严格子集
输出相关性与配对差，判断"盆地不稳定"是真现象还是配对假象。
"""
import numpy as np, json, sys
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

IN = sys.argv[1] if len(sys.argv) > 1 else "experiments/a4/a4_robust.json"
d = json.load(open(IN)); rows = d["rows"]
X=np.array([r["x"] for r in rows]); Y=np.array([r["y"] for r in rows])
YAW=np.array([r["yaw"] for r in rows]); SP=np.array([r["speed"] for r in rows])
TK=np.array([r["tk"] for r in rows]); N=len(rows)
P=np.stack([X,Y],1); tree=cKDTree(P)

def disjoint_pairs(dmax, dyaw_max=180.0, gap=15.0):
    """贪心互斥配对：按候选距离升序，每帧最多出现在一对里。"""
    cand=[]
    for i in range(N):
        ds,js=tree.query(P[i],k=min(40,N))
        for dd_,jj in zip(ds,js):
            if jj<=i: continue
            if dd_>=dmax: break
            if abs(TK[jj]-TK[i])<gap: continue
            dy=abs((YAW[jj]-YAW[i]+np.pi)%(2*np.pi)-np.pi)
            if dy>np.radians(dyaw_max): continue
            cand.append((dd_,i,jj))
    cand.sort()
    used=set(); out=[]
    for dd_,i,jj in cand:
        if i in used or jj in used: continue
        used.add(i); used.add(jj); out.append((i,jj,dd_))
    return out

def icc11(a,b):
    x=np.stack([a,b],1); n,k=x.shape; gm=x.mean(); row=x.mean(1)
    msb=k*((row-gm)**2).sum()/(n-1); msw=((x-row[:,None])**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw+1e-12)

print(f"IN={IN}  n={N}")
for tag in ("along","lat"):
    RHO=np.array([r[f"rho_{tag}"] for r in rows])
    print(f"\n{'='*78}\n### rho_{tag}: 互斥配对 + 子集筛选\n{'='*78}")
    print(f"{'dmax':>5s} {'dyaw':>5s} {'npair':>5s} {'subset':>12s} {'n':>4s} {'r':>8s} {'ICC':>8s} {'dmed':>7s}")
    for dmax,dyaw in [(0.3,180),(0.5,180),(0.8,180),(1.2,180),(1.5,180),(1.5,10)]:
        pr=disjoint_pairs(dmax,dyaw)
        if len(pr)<6: 
            print(f"{dmax:5.1f} {dyaw:5.0f} {len(pr):5d}  (太少跳过)"); continue
        ia=np.array([p[0] for p in pr]); ib=np.array([p[1] for p in pr])
        ra,rb=RHO[ia],RHO[ib]
        subsets=[
            ("全部", np.ones(len(ra),bool)),
            ("去地板>0.11", (ra>0.11)&(rb>0.11)),
            ("去删失<2.49", (ra<2.49)&(rb<2.49)),
            ("去地板+删失", (ra>0.11)&(rb>0.11)&(ra<2.49)&(rb<2.49)),
            ("中段[0.3,2.0]", (ra>0.3)&(ra<2.0)&(rb>0.3)&(rb<2.0)),
        ]
        first=True
        for nm,m in subsets:
            if m.sum()<5:
                continue
            r=pearsonr(ra[m],rb[m])[0]
            ic=icc11(ra[m],rb[m])
            dm=np.median(rb[m]-ra[m])
            pre=f"{dmax:5.1f} {dyaw:5.0f} {len(pr):5d}" if first else f"{'':>5s} {'':>5s} {'':>5s}"
            print(f"{pre} {nm:>12s} {int(m.sum()):4d} {r:+8.3f} {ic:+8.3f} {dm:+7.2f}")
            first=False
