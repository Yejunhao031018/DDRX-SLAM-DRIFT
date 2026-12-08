#!/usr/bin/env python3
"""核查 a4_analysis.py 的 icc11() 是否有 bug。

Math check: 对两个测量 (a,b)、等方差时
  ICC(1,1) = 2 r sa sb / (sa^2+sb^2)  ==>  sa=sb 时 ICC == r
所以若 r=-0.19 而 ICC=-0.996，二者矛盾，必有 bug。

本脚本：用正确实现 vs 原实现，对同一批配对重算，并打印中间量。
"""
import numpy as np, json
from scipy.spatial import cKDTree
from scipy.stats import pearsonr

d=json.load(open("experiments/a4/a4_robust.json")); rows=d["rows"]
X=np.array([r["x"] for r in rows]); Y=np.array([r["y"] for r in rows])
TK=np.array([r["tk"] for r in rows]); N=len(rows)
P=np.stack([X,Y],1); tree=cKDTree(P)
dd,ii=tree.query(P,k=min(60,N))
pairs=[]
for i in range(N):
    for j in range(1,dd.shape[1]):
        if dd[i,j]>=1.5: break
        jj=ii[i,j]
        if jj<=i: continue
        if abs(TK[jj]-TK[i])<15: continue
        pairs.append((i,jj))
print(f"pairs={len(pairs)}")

def icc_original(a,b):
    """a4_analysis.py 原实现（可疑）"""
    x=np.stack([a,b]); n,k=x.shape[1],2
    gm=x.mean()
    msb=k*((x.mean(1)-gm)**2).sum()/(n-1)     # <-- x.mean(1) 是"每行的均值"(只有2个值!)
    msw=((x-x.mean(1,keepdims=True))**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw+1e-12), msb, msw

def icc_correct(a,b):
    """正确 ICC(1,1): 每【配对】的均值"""
    x=np.stack([a,b],1)          # (n,2)
    n,k=x.shape
    gm=x.mean()
    row=x.mean(1)                # 每配对的均值 (n,)
    msb=k*((row-gm)**2).sum()/(n-1)
    msw=((x-row[:,None])**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw+1e-12), msb, msw

for tag in ("along","lat"):
    RHO=np.array([r[f"rho_{tag}"] for r in rows])
    ia=np.array([p[0] for p in pairs]); ib=np.array([p[1] for p in pairs])
    ra,rb=RHO[ia],RHO[ib]
    ok=(ra<2.49)&(rb<2.49)
    ra,rb=ra[ok],rb[ok]
    r=pearsonr(ra,rb)[0]
    print(f"\n=== {tag}  n={len(ra)}  Pearson r={r:+.3f}")
    print(f"    var(a)={ra.var():.3f} var(b)={rb.var():.3f}  mean(a)={ra.mean():.3f} mean(b)={rb.mean():.3f}")
    print(f"    ICC 理论预期(2r sa sb/(sa²+sb²)) = {2*r*ra.std()*rb.std()/(ra.var()+rb.var()):+.3f}")
    io,msbo,mswo=icc_original(ra,rb)
    ic,msbc,mswc=icc_correct(ra,rb)
    print(f"    原实现: ICC={io:+.4f}  MSB={msbo:.4f} MSW={mswo:.4f}   <-- MSB≈0 说明算错")
    print(f"    正确:   ICC={ic:+.4f}  MSB={msbc:.4f} MSW={mswc:.4f}")
