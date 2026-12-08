#!/usr/bin/env python3
"""A2 收尾：把 ROC 变成【可部署的工作点】。

论文需要回答：给定验收判据，接受率/漏检率/误拒率各是多少？
好的验收不是 AUC 高，而是"接受的结果里错的比例低"（precision）。

三个候选方案：
  S1 只用 inlier >= t
  S2 只用 rms <= t
  S3 联合: inlier>=t1 且 rms<=t2
对每个方案给：接受率、接受中的错误率(precision 视角)、被拒但本来正确的比例(误拒)

并单独报告"confidently-wrong"（inlier 高但错）的残留比例 —— 这是方法诚实性的关键。
"""
import numpy as np, json

d=json.load(open("experiments/a2/a2_roc.json"))
ok=np.array([r["ok_rel"] for r in d])
inl=np.array([r["inlier"] for r in d]); rms=np.array([r["rms"] for r in d])
e=np.array([r["e"] for r in d]); base=np.array([r["base"] for r in d])
err=e-base
N=len(d)
print(f"n={N}  真正成功={ok.sum()} ({ok.mean()*100:.0f}%)  失败={(~ok).sum()}")

def report(acc_mask, name):
    nacc=int(acc_mask.sum())
    if nacc==0:
        print(f"  {name:26s} 接受 0"); return
    # 接受中的错误率
    bad_in_acc=int((~ok & acc_mask).sum())
    good_rej=int((ok & ~acc_mask).sum())
    # 被接受样本的误差 p95
    p95=np.percentile(err[acc_mask], 95)
    print(f"  {name:26s} 接受={nacc:4d}({nacc/N*100:4.0f}%)  "
          f"其中配错={bad_in_acc:3d}({bad_in_acc/nacc*100:4.1f}%)  "
          f"误拒正确={good_rej:3d}  接受集err p95={p95:5.2f}m")

print("\n### S1: 仅 inlier 阈值")
for t in (0.90,0.95,0.98,0.99,1.0):
    report(inl>=t, f"inlier>={t}")

print("\n### S2: 仅 rms 阈值")
for t in (0.10,0.12,0.15,0.20):
    report(rms<=t, f"rms<={t}")

print("\n### S3: 联合 inlier>=0.9 且 rms<=t")
for t in (0.12,0.15,0.18):
    report((inl>=0.90)&(rms<=t), f"inl>=0.90 & rms<={t}")
print("\n### S3b: inlier>=0.98 且 rms<=t")
for t in (0.12,0.15):
    report((inl>=0.98)&(rms<=t), f"inl>=0.98 & rms<={t}")

print("\n### 危险子集：confidently-wrong（inlier>=0.9 但错）")
cw=(~ok)&(inl>=0.9)
print(f"  n={cw.sum()}  占全部失败 {cw.sum()/(~ok).sum()*100:.0f}%")
print(f"  它们的误差: med={np.median(e[cw]):.2f} p90={np.percentile(e[cw],90):.2f}")
print(f"  它们的注入偏移 mag: med={np.median([d[i]['mag'] for i in np.where(cw)[0]]):.2f}")
# 这类样本 rms 是否更高？
print(f"  cw 的 rms: med={np.median(rms[cw]):.4f}  vs 成功 med={np.median(rms[ok]):.4f}")
# 用 rms 能否识别出它们
for t in (0.12,0.13,0.15):
    caught=int((cw&(rms>t)).sum())
    print(f"  rms>{t} 能识别出 {caught}/{cw.sum()} 个 confidently-wrong")

print("\n### 误差 <0.5m 的'近失'样本（可接受但有偏）")
near=(~ok)&(err<0.5)
print(f"  n={near.sum()}  inlier med={np.median(inl[near]) if near.sum() else 0:.3f}")

print("\n### 结论草稿")
print("  验收用 inlier>=0.90 且 rms<=0.12：")
m=(inl>=0.90)&(rms<=0.12)
print(f"    接受 {m.sum()}/{N}，接受集里配错 {(~ok&m).sum()}，"
      f"配错率 {(~ok&m).sum()/max(m.sum(),1)*100:.1f}%")
