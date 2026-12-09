#!/usr/bin/env python3
"""A1-e：yaw 步长准则能否从【跟踪窗口】推广到【重定位窗口】？

## 为什么必须做

a1_yawstep.py 在 track 窗口（±1 m/0.5，±5°/2.5°→1.25°）上证明了：
    半步长(step/2) 必须落进精配 yaw 盆地(~0.7°)，即 step ≤ 2×盆地 ≈1.4°。
部署据此把 corr_yaw_step 从 2.5° 改成 1.25°。

但重定位窗口是另一套网格：corr_reloc_range=5.0 / step=1.5，yaw ±15 / step=7.5。
按同一条准则，7.5° 的半步长 3.75° 远大于盆地，应当失败——yaml 里注明"未单独标定"。
本实验就是补这一格，同时回答审稿人会问的第二个问题：

    "你的准则是某一个窗口的巧合，还是跨窗口成立？"

## 设计

固定 d=2.0 m（沿速度方向，稳在 ±5 m 窗口内），只改 yaw 步长：
    YAW_STEPS = [7.5, 3.75, 2.5, 1.25]        （deployed 起，逐次减半）
dyaw 取 5 个值 {0, 0.75, 1.5, 2.25, 3.0}，**不对齐任何一档网格节点**，
用于排除 a1_yaw 里那种"格点对齐假象"：如果某档步长只在自己节点上好看，
均值会把它抹掉；dyaw=0 那一列是阴性对照（应当各档相同）。

判据同论文：fail := e − base > 0.10 m，只用 base < 0.12 m 的干净帧。
误差用本体系相对位姿 inv(T_est)·T_true（无杠杆放大）。

同时记录耗时——这是本实验的关键：track 窗口里 yaw 细化近乎免费（63→63 ms），
但 reloc 窗口候选数是 (13×13×yaw) 量级，yaw 细化不该免费。到底多贵要实测。

输出 experiments/a1/a1_yawstep_reloc.json
"""
import json
import os
import sys
import time

import numpy as np
import rosbag
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, "src/lidar_localization/scripts")
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass


MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = os.environ.get("OUT", "experiments/a1/a1_yawstep_reloc.json")
rng = np.random.default_rng(20261221)

# 重定位窗口（范围/角度与 map_localizer.yaml 的 corr_reloc_* 一致）
CORR_R = 5.0
# 平移步长。历史：yaml 曾是 1.5（旧值），a1_reloc_transstep 证明 1.5 的半步长
# 0.75 m 已吃掉平移盆地 → 29% 失败，1.0 只 8%，故部署已改 1.0。
# 本脚本默认 1.5 是为了**保留当时那一轮的原始条件**；要复现"平移已修好后的
# yaw 扫描"必须设 CORR_S=1.0（见 a1_yawstep_reloc_s1.0.json）。
CORR_S = float(os.environ.get("CORR_S", "1.5"))
YAW_R = 15.0
YAW_STEPS = [7.5, 3.75, 2.5, 1.25]

DMAG = 2.0
DYAWS = [0.0, 0.75, 1.5, 2.25, 3.0]   # 均不对齐 7.5/3.75/2.5/1.25 的节点
STRIDE = int(os.environ.get("STRIDE", "10"))   # 冒烟测试可设大
LIMIT = int(os.environ.get("LIMIT", "0")) or None

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print("map vox0.25=%d" % len(mp25), flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]
t0 = ts_[0]


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


bg = rosbag.Bag(BAG)
scans = []
i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % STRIDE == 0 and i >= 30 and (LIMIT is None or len(scans) < LIMIT):
        ta = m.header.stamp.to_sec()
        n, ps = m.width * m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields],
                       "formats": ["<f4"] * len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        scans.append((ta, xyz))
    i += 1
bg.close()
print("scans=%d" % len(scans), flush=True)


def err(T, ref):
    """本体系相对位姿误差（无杠杆放大）：|| inv(T_est)·T_true 的平移 ||。"""
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


def err_ang(T, ref):
    Rr = (np.linalg.inv(T) @ ref)[:3, :3]
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec())))


REP = Reporter("A1-e reloc yaw 步长", total=len(scans))
rows = []
for si, (ta, xyz) in enumerate(scans):
    tk = ta - t0
    if tk < 2 or tk > tr[-1] - 2:
        continue
    Ttrue = pose_at(tk)
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    Tb, ib, rb_ = ML.point_to_plane(src, mp25, mn25, tree25, Ttrue.copy(),
                                    max_dist=0.4, iters=30, dof=(2, 3, 4))
    base = err(Tb, Ttrue)
    if base > 0.12:
        continue
    i0 = int(np.clip(np.searchsorted(ts_, ta), 1, len(ts_) - 2))
    vvec = (tvec[i0 + 1, :2] - tvec[i0 - 1, :2]) / (ts_[i0 + 1] - ts_[i0 - 1])
    sp = float(np.linalg.norm(vvec))
    h = vvec / sp if sp > 0.2 else np.array([1.0, 0.0])

    rec = dict(tk=float(tk), base=float(base), v=sp, n=int(len(src)), cases={})
    for dyaw in DYAWS:
        a = np.radians(dyaw)
        Rz = np.eye(3)
        Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        T0 = Ttrue.copy()
        T0[:3, :3] = Rz @ Ttrue[:3, :3]
        T0[:3, 3] = Ttrue[:3, 3] + np.array([h[0], h[1], 0.0]) * DMAG
        for ys in YAW_STEPS:
            t = time.perf_counter()
            T, inl, rms, sc, sc0 = ML.correlative_multiscale_align(
                src, mp25, mn25, tree25, T0.copy(),
                corr=(CORR_R, CORR_S), corr_yaw=(YAW_R, ys),
                fine=(0.4, 30), constrain_3dof=True, prefer_init=False)
            rec["cases"]["y%g_d%g" % (ys, dyaw)] = dict(
                yaw_step=ys, dyaw=dyaw,
                e=err(T, Ttrue), eang=err_ang(T, Ttrue),
                inl=float(inl), rms=float(rms),
                t=float((time.perf_counter() - t) * 1000))
    rows.append(rec)
    REP.update(si + 1, note="帧 %d tk=%.0f base=%.3f" % (len(rows), tk, base))

n = len(rows)
print("\n干净帧 %d（base<0.12，3-DOF）" % n, flush=True)


def boot_ci(flags, B=2000):
    a = np.array(flags, float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(a), (B, len(a)))
    m = a[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {}
print("\nd=%.1f m，重定位窗口 ±%.0f m/%.1f，yaw ±%.0f°" % (DMAG, CORR_R, CORR_S, YAW_R))
print("%-8s %-6s %-22s %-10s %-9s %-7s %s" %
      ("yaw步长", "半步长", "fail / 95%CI", "err_p50", "ang_p50", "inl_p50", "t_ms"))

# 逐 (步长, dyaw) 的格子
per = {}
for ys in YAW_STEPS:
    for dyaw in DYAWS:
        k = "y%g_d%g" % (ys, dyaw)
        cs = [x["cases"][k] for x in rows]
        fl = [c["e"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
        per[k] = dict(yaw_step=ys, dyaw=dyaw, n=n,
                      fail=float(np.mean(fl)), ci=boot_ci(fl),
                      e_p50=float(np.median([c["e"] for c in cs])),
                      e_p90=float(np.percentile([c["e"] for c in cs], 90)),
                      ang_p50=float(np.median([c["eang"] for c in cs])),
                      ang_p90=float(np.percentile([c["eang"] for c in cs], 90)),
                      inl_p50=float(np.median([c["inl"] for c in cs])),
                      t_ms=float(np.median([c["t"] for c in cs])))

# 按步长聚合（对 dyaw 取均值 → 抹掉格点对齐假象）
for ys in YAW_STEPS:
    keys = ["y%g_d%g" % (ys, d) for d in DYAWS]
    sub = [per[k] for k in keys]
    s = dict(yaw_step=ys, half_step=ys / 2.0, n=n * len(DYAWS),
             fail=float(np.mean([p["fail"] for p in sub])),
             fail_min=float(min(p["fail"] for p in sub)),
             fail_max=float(max(p["fail"] for p in sub)),
             e_p50=float(np.median([p["e_p50"] for p in sub])),
             e_p90=float(np.median([p["e_p90"] for p in sub])),
             ang_p50=float(np.median([p["ang_p50"] for p in sub])),
             ang_p90=float(np.median([p["ang_p90"] for p in sub])),
             inl_p50=float(np.median([p["inl_p50"] for p in sub])),
             t_ms=float(np.median([p["t_ms"] for p in sub])))
    summary["y%g" % ys] = s
    print("%-8g %-6.2f %5.0f%% (%3.0f-%3.0f) %-6s %6.3f %7.2f° %6.2f %6.1f" % (
        ys, ys / 2, 100 * s["fail"], 100 * s["fail_min"], 100 * s["fail_max"], "",
        s["e_p50"], s["ang_p50"], s["inl_p50"], s["t_ms"]))

print("\n阴性对照（dyaw=0，各档步长应当相同）")
for ys in YAW_STEPS:
    p = per["y%g_d0" % ys]
    print("  step %-5g fail %4.0f%%  e_p50 %.3f  t %.1f ms" %
          (ys, 100 * p["fail"], p["e_p50"], p["t_ms"]))

# 单调性（只用 dyaw>0 的格子，避免格点对齐污染）
try:
    from scipy.stats import spearmanr
    xs, ys_ = [], []
    for x in rows:
        for d in DYAWS:
            if d == 0:
                continue
            for ys in YAW_STEPS:
                c = x["cases"]["y%g_d%g" % (ys, d)]
                xs.append(ys)
                ys_.append(1.0 if c["e"] - x["base"] > 0.10 else 0.0)
    rho, p = spearmanr(xs, ys_)
    print("\nSpearman(step, fail｜dyaw>0) = %+.3f  p=%.2g" % (rho, p))
    summary["_spearman"] = dict(rho=float(rho), p=float(p))
except Exception as e:
    print("spearman 失败:", e)

# 半分位准则：fail 不再随步长下降的位置
try:
    f = [summary["y%g" % s]["fail"] for s in YAW_STEPS]
    plateau = None
    for j in range(1, len(f)):
        if f[j] >= f[j - 1] - 0.01:      # 不再有 ≥1pp 的收益
            plateau = YAW_STEPS[j - 1]
            break
    print("平台起点（再细化收益 <1pp）: %s° → 半步长 %.2f°" %
          (plateau, plateau / 2 if plateau else float("nan")))
    summary["_plateau_step"] = plateau
except Exception:
    pass

json.dump(dict(rows=rows, summary=summary, per=per, n=n,
               dmag=DMAG, dyaws=DYAWS, yaw_steps=YAW_STEPS,
               corr=(CORR_R, CORR_S), yaw_range=YAW_R),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d yaw步长 × %d dyaw" % (n, len(YAW_STEPS), len(DYAWS)))
