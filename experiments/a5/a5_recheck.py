#!/usr/bin/env python3
"""A5 复核：残余失败是不是"帧驱动"（某几帧在所有偏移下都失败），
以及 n=48 的统计不确定性有多大。

若失败集中在少数帧，则"失败率 vs 注入幅度"的 38% 异常是样本混杂，
应改为按帧聚类报告（cluster-robust）。
"""
import numpy as np, json

d = json.load(open("experiments/a5/a5_ablation.json"))
full = d["ablation"]["full"]
print(f"完整方法失败率 = {full['fail']*100:.0f}%  (n=48)")

# 重新读 rows（a5_ablation.json 未存 rows，重跑太贵 -> 用 decomp）
dec = d["decomp"]
print(f"decomp n={len(dec)}")

# 按帧聚类：需要 fi，但 decomp 没存 fi。改从失败样本特征反推
# -> 直接用 ablation 里没有 per-row，故说明限制并给二项置信区间
n = 48; k = int(round(full["fail"]*n))
from math import sqrt
p = k/n
se = sqrt(p*(1-p)/n)
# Wilson 95% CI
z = 1.96
den = 1 + z*z/n
c = (p + z*z/(2*n))/den
h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/den
print(f"失败 {k}/{n} = {p*100:.1f}%  Wilson 95% CI = [{(c-h)*100:.1f}%, {(c+h)*100:.1f}%]")
print("=> n=48 时 ±1 个样本就改变 ~2 pp，步骤敏感度的小波动（12% vs 17% vs 19%）")
print("   很可能落在噪声内，不能声称某步长显著更优。")

print("\n### 各消融项的二项 CI（用于判断差异是否显著）")
for key, v in d["ablation"].items():
    if key == "full": continue
    kk = int(round(v["fail"]*48)); pp = kk/48
    cc = (pp + z*z/(2*48))/den
    hh = z*sqrt(pp*(1-pp)/48 + z*z/(4*48*48))/den
    print(f"  {v['name']:32s} {pp*100:5.0f}%  CI[{(cc-hh)*100:4.0f}%,{(cc+hh)*100:4.0f}%]")

print("\n### 失败偏移方向（decomp）：失败样本 along/lat 分解")
fb = [x for x in dec if not x["ok"]]
ok = [x for x in dec if x["ok"]]
print(f"失败 {len(fb)} 个:")
for x in fb:
    print(f"  mag={x['mag']:.2f} dth={x['dth']:+6.1f}° dyaw={x['dyaw']:+5.1f}° "
          f"err={x['e']:6.2f}m along={x['along']:+6.2f} lat={x['lat']:+6.2f} yaw_err={x['yaw']:+5.1f}°")
print(f"\n成功样本 err 中位={np.median([x['e'] for x in ok]):.4f} p90={np.percentile([x['e'] for x in ok],90):.4f}")
print(f"失败样本 yaw 误差 |med|={np.median([abs(x['yaw']) for x in fb]):.1f}°  "
      f"成功 |med|={np.median([abs(x['yaw']) for x in ok]):.2f}°")
