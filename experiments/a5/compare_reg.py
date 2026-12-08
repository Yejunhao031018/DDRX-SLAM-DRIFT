#!/usr/bin/env python3
"""按时间对齐对比 repro_bag.sh 改前/改后 eval.csv（只在 good 段比较）。

上一版按索引对齐是错的：改前/改后输出帧数不同（2464 vs 2462），
LOST 段输出冻结/跳变，索引错位会让"逐帧"统计完全失真。
"""
import csv, sys, numpy as np

def load(p):
    rows = list(csv.DictReader(open(p)))
    t = np.array([float(r["t"]) for r in rows])
    e = np.array([float(r["err_new"]) for r in rows])
    g = np.array([int(r["good"]) for r in rows])
    yw = np.array([abs(float(r["new_yaw"]) - float(r["gt_yaw"])) for r in rows])
    return t, e, g, yw

ta, ea, ga, ya = load(sys.argv[1])
tb, eb, gb, yb = load(sys.argv[2])

# 共同时间栅格：两边都有 good 的时间点
tt = np.intersect1d(np.round(ta[ga == 1], 2), np.round(tb[gb == 1], 2))
ia = np.searchsorted(np.round(ta, 2), tt); ib = np.searchsorted(np.round(tb, 2), tt)
va = ea[ia]; vb = eb[ib]; wa = ya[ia]; wb = yb[ib]
print(f"共同 good 时间点 n={len(tt)}")
print(f"{'':14s} {'改前':>10s} {'改后':>10s} {'相对':>9s}")
print("-"*48)
for nm, x, y in [("err med", va, vb), ("err mean", va, vb), ("err p90", va, vb),
                 ("err p99", va, vb), ("err max", va, vb), ("yaw med", wa, wb), ("yaw p90", wa, wb)]:
    if nm.endswith("med"):
        a_, b_ = np.median(x), np.median(y)
    elif nm.endswith("mean"):
        a_, b_ = x.mean(), y.mean()
    elif nm.endswith("p90"):
        a_, b_ = np.percentile(x, 90), np.percentile(y, 90)
    elif nm.endswith("p99"):
        a_, b_ = np.percentile(x, 99), np.percentile(y, 99)
    else:
        a_, b_ = x.max(), y.max()
    rel = (b_-a_)/a_*100 if a_ > 1e-9 else 0
    print(f"  {nm:12s} {a_:10.4f} {b_:10.4f} {rel:+8.1f}%")

d = vb - va
print(f"\n逐帧(共同 good 时间点): 改善 {(d<-0.02).sum()}  退化 {(d>0.02).sum()}  持平 {(np.abs(d)<=0.02).sum()}")
print(f"  平均改善 Δerr = {d.mean():+.4f} m  (负=变好)")
for th in (0.2, 0.3, 0.5):
    print(f"  err>{th:<4.1f}: 改前 {(va>th).sum():4d} -> 改后 {(vb>th).sum():4d}")
