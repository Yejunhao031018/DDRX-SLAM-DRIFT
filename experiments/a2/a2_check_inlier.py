#!/usr/bin/env python3
"""A2 关键疑点：inlier 的 AUC=0.993 是不是"退化解"造成的假象？

假设：ICP 失败时会滑到一片平坦区域（地面/墙），所有点都贴着平面，
      inlier 虚高、rms 也低 —— 这时 inlier/rms 就判不出"配错了"。

检验：
  1) 失败样本的 inlier/rms 分布：是否真的高/低
  2) 失败样本的位移：是否"沿航向滑了一段"(退化解特征)
  3) 失败样本的平面度：法向方差（全贴平面 -> 法向几乎一致）
  4) 关键：只用【位移合理但配错】的样本(inlier/rms 高但误差大)，
     看 inlier/rms 还能不能判出来
"""
import numpy as np, json
d=json.load(open("experiments/a2/a2_roc.json"))
ok=np.array([r["ok_rel"] for r in d])
inl=np.array([r["inlier"] for r in d]); rms=np.array([r["rms"] for r in d])
e=np.array([r["e"] for r in d]); base=np.array([r["base"] for r in d])
mag=np.array([r["mag"] for r in d])

print(f"n={len(d)}  成功={ok.sum()} 失败={(~ok).sum()}")
print("\n### inlier / rms 在成功 vs 失败上的分布")
for nm,x in [("inlier",inl),("rms",rms),("e-base",e-base)]:
    print(f"  {nm:8s} 成功: med={np.median(x[ok]):8.4f} p10={np.percentile(x[ok],10):8.4f} | "
          f"失败: med={np.median(x[~ok]):8.4f} p90={np.percentile(x[~ok],90):8.4f}")

print("\n### 失败样本按 inlier 分层：是不是有一批'高inlier但错'的")
for lo,hi in [(0,0.5),(0.5,0.8),(0.8,0.95),(0.95,0.99),(0.99,1.01)]:
    m=(~ok)&(inl>=lo)&(inl<hi)
    if m.sum()==0: continue
    print(f"  inlier∈[{lo},{hi}): n={m.sum():3d}  err med={np.median(e[m]):7.2f}m  "
          f"rms med={np.median(rms[m]):.3f}  |displacement| med={np.median(e[m]):.2f}")

print("\n### 区分两类失败")
# 类别1: 明显失败（inlier低）
c1=(~ok)&(inl<0.9)
# 类别2: confidently wrong（inlier高但错）—— 这是真正危险的
c2=(~ok)&(inl>=0.9)
print(f"  明显失败(inlier<0.9): n={c1.sum()} err med={np.median(e[c1]) if c1.sum() else 0:.2f}")
print(f"  confidently-wrong(inlier>=0.9): n={c2.sum()} err med={np.median(e[c2]) if c2.sum() else 0:.2f}")
if c2.sum()>0:
    print(f"    这些样本的 mag(注入偏移) med={np.median(mag[c2]):.2f}  "
          f"err med={np.median(e[c2]):.2f}  说明它们收敛到了'别的地方'")

# 只用 c2 这类的样本 + 成功样本，看 inlier 还能判吗
print("\n### 危险子集：如果只看 confidently-wrong 和 成功样本，inlier 还能判吗")
from sklearn.metrics import roc_auc_score
sel=ok|c2
y=ok[sel]
print(f"  n={sel.sum()} 正={y.sum()}")
print(f"  AUC(inlier)={roc_auc_score(y,inl[sel]):.3f}")
print(f"  AUC(rms 越低)={roc_auc_score(y,-rms[sel]):.3f}")
sf=np.array([r.get("s_fin",0) for r in d])
print(f"  AUC(收敛后距离场分)={roc_auc_score(y,sf[sel]):.3f}")
sharp=np.array([r.get("s_sharp",0) for r in d])
print(f"  AUC(峰值锐度)={roc_auc_score(y,sharp[sel]):.3f}")

# 两阶段验收：先 inlier 粗筛、再用距离场分数细判
print("\n### 联合判据：inlier>=0.9 后再用 s_fin 判（模拟两级验收）")
m0=inl>=0.9
if m0.sum()>0:
    y2=ok[m0]
    if y2.sum()>0 and (~y2).sum()>0:
        print(f"  进入二级的样本 n={m0.sum()} (成功 {y2.sum()}, 失败 {(~y2).sum()})")
        print(f"  AUC(s_fin)={roc_auc_score(y2,sf[m0]):.3f}")
        print(f"  AUC(s_sharp)={roc_auc_score(y2,sharp[m0]):.3f}")
