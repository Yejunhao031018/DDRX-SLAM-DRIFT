#!/usr/bin/env python3
"""查残余失败：本方法在 1.5-3.0m 偏移上仍有 ~20% 失败，它们是什么？

假设：这些是"本来就配不上地图"的帧（base 本身很大，如 8.9/26.5m，
      说明该帧与地图根本不同源/已偏离地图覆盖区），不是方法的问题。

检验：
  1) 失败帧的 base 分布 vs 成功帧
  2) 排除 base>0.12（与论文一致的基线过滤）后，失败率降到多少
  3) 失败帧在地图上的位置（是否出了覆盖区）
  4) 按速度分箱
"""
import numpy as np, json

d=json.load(open("experiments/a3/a3_final.json"))
rows=d["rows"]; OFFS=[0.0,0.5,1.0,1.5,2.0,2.5,3.0]
print(f"总帧={len(rows)}")

base=np.array([r["base"] for r in rows]); sp=np.array([r["sp"] for r in rows])
print(f"\n### 基线误差分布")
print(f"  全帧: med={np.median(base):.3f}  p90={np.percentile(base,90):.3f}  max={base.max():.2f}")
good=base<0.12
print(f"  base<0.12 的帧: {good.sum()}/{len(base)} = {good.mean()*100:.0f}%")
print(f"  base>1.0 的帧(根本对不上): {(base>1.0).sum()}")

print(f"\n### 各偏移失败率：全部 vs 仅 base<0.12（论文口径）")
print(f"{'off':>5s} | {'全部失败':>9s} {'n':>3s} | {'base<0.12失败':>13s} {'n':>3s}")
for off in OFFS:
    f_all=[r[f"off{off}"]["ours"]-r["base"]>0.10 for r in rows]
    f_good=[r[f"off{off}"]["ours"]-r["base"]>0.10 for r,g in zip(rows,good) if g]
    print(f"{off:5.1f} | {np.mean(f_all)*100:8.0f}% {len(f_all):3d} | "
          f"{np.mean(f_good)*100:12.0f}% {len(f_good):3d}")

print(f"\n### 失败帧的 base 值（off=2.0m）")
fails=[(r["base"],r["off2.0"]["ours"],r["sp"]) for r in rows if r["off2.0"]["ours"]-r["base"]>0.10]
for b,e,v in sorted(fails,reverse=True):
    print(f"  base={b:7.3f}  err={e:7.3f}  v={v:5.1f}  {'<- 本来就没配上' if b>0.5 else ''}")

print(f"\n### 按速度分箱（base<0.12, off=2.0）")
for lo,hi in [(0,3),(3,8),(8,15),(15,40)]:
    m=good&(sp>=lo)&(sp<hi)
    if m.sum()<3: continue
    sub=[r for r,g in zip(rows,good) if g and lo<=r["sp"]<hi]
    fr=[r["off2.0"]["ours"]-r["base"]>0.10 for r in sub]
    print(f"  v∈[{lo},{hi}): n={len(sub):2d}  失败率={np.mean(fr)*100:3.0f}%")

print(f"\n### 时间序列：失败是否成簇（高动态段）")
for off in (1.5,2.0):
    seq=[(r["tk"],r[f"off{off}"]["ours"]-r["base"]>0.10) for r in rows]
    s=" ".join("X" if f else "." for _,f in seq)
    print(f"  off={off}: {s}   (X=失败, 每字符一帧, tk 递增)")
