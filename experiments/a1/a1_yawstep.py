#!/usr/bin/env python3
"""A1-d：yaw 通道的瓶颈是【搜索格点的量化步长】，不是【搜索范围】。

## 为什么必须做这个实验

a1_yaw.py 里方法一列出现锯齿：yaw 恰好落在搜索网格节点上时失败率≈0%
（yaw=0/5/10 度），偏离节点越远失败率越高（yaw=1° 时 28~41%）。
这看起来像"方法解决了 yaw"，实际上是**格点对齐假象**：

    搜索只能在 ±yaw_step/2 内定位真值，残余 yaw 误差 ≈ 到最近节点的距离；
    而点对面精配（yaw 自由）的收敛盆地只有 0.7~0.9°（a1_yaw.json 的 knee），
    比 track 窗口的半步长 1.25° 还窄 → 精配吃不掉量化残差。

本实验固定同一个偏移（d=0.5 m, dyaw=1.0°，正好在两个 2.5° 节点正中间，
量化残差最大），只改 corr_yaw 的步长，看失败率是否随步长单调下降。

  * 若下降 → 结论成立：yaw 恢复的瓶颈是量化，不是范围/盆地
  * 若不降 → 说明另有原因（结构歧义），必须撤回"量化"解释

输出 experiments/a1/a1_yawstep.json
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
OUT = "experiments/a1/a1_yawstep.json"
rng = np.random.default_rng(20261220)

# 固定偏移：d=0.5 m 沿航向，dyaw=1.0°（track 窗口 [−5,5]/2.5 的正中间）
DMAG = 0.5
DYAW = 1.0
# 只改 yaw 步长；范围固定 track 的 ±5°
YAW_STEPS = [2.5, 1.25, 0.625]
CORR_R = 1.0
CORR_S = 0.5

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
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    ta = m.header.stamp.to_sec()
    n, ps = m.width * m.height, m.point_step
    dt = np.dtype({"names": [f.name for f in m.fields],
                   "formats": ["<f4"] * len(m.fields),
                   "offsets": [f.offset for f in m.fields], "itemsize": ps})
    rb = np.frombuffer(m.data, dtype=dt, count=n)
    xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
    xyz = xyz[np.isfinite(xyz).all(1)]
    scans.append((ta, xyz))
bg.close()
print("scans=%d" % len(scans), flush=True)


def err(T, ref):
    """本体系相对平移误差（无杠杆放大）。"""
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


def err_ang(T, ref):
    Rr = (np.linalg.inv(T) @ ref)[:3, :3]
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec())))


REP = Reporter("A1-d yaw 步长", total=len(scans))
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

    T0 = Ttrue.copy()
    a = np.radians(DYAW)
    Rz = np.eye(3)
    Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T0[:3, :3] = Rz @ Ttrue[:3, :3]
    T0[:3, 3] = Ttrue[:3, 3] + np.array([h[0], h[1], 0.0]) * DMAG

    rec = dict(tk=float(tk), base=float(base), v=sp, steps={})
    for ys in YAW_STEPS:
        t = time.perf_counter()
        T, inl, rms, sc, sc0 = ML.correlative_multiscale_align(
            src, mp25, mn25, tree25, T0.copy(),
            corr=(CORR_R, CORR_S), corr_yaw=(5.0, ys),
            fine=(0.4, 30), constrain_3dof=True, prefer_init=False)
        rec["steps"]["y%g" % ys] = dict(
            e=err(T, Ttrue), eang=err_ang(T, Ttrue),
            inl=float(inl), rms=float(rms), t=float((time.perf_counter() - t) * 1000))
    rows.append(rec)
    REP.update(si + 1, note="帧 %d tk=%.0f base=%.3f" % (len(rows), tk, base))

n = len(rows)
print("\n干净帧 %d" % n, flush=True)


def boot_ci(flags, B=2000):
    a = np.array(flags, float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(a), (B, len(a)))
    m = a[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {}
print("\n偏移固定为 d=%.1f m, dyaw=%.1f°，范围固定 ±5°，只改 yaw 步长" % (DMAG, DYAW))
print("%-8s %-22s %-12s %-10s %s" % ("yaw步长", "fail / 95%CI", "err_p50", "ang_p50", "t_ms"))
for ys in YAW_STEPS:
    k = "y%g" % ys
    cs = [x["steps"][k] for x in rows]
    fl = [c["e"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
    s = dict(step=ys, n=n, fail=float(np.mean(fl)), ci=boot_ci(fl),
             e_p50=float(np.median([c["e"] for c in cs])),
             e_p90=float(np.percentile([c["e"] for c in cs], 90)),
             ang_p50=float(np.median([c["eang"] for c in cs])),
             ang_p90=float(np.percentile([c["eang"] for c in cs], 90)),
             inl_p50=float(np.median([c["inl"] for c in cs])),
             t_ms=float(np.median([c["t"] for c in cs])))
    summary[k] = s
    print("%-8g %4.0f%% (%2.0f-%2.0f)%11s %6.3f %8.2f° %7.1f" % (
        ys, 100 * s["fail"], 100 * s["ci"][0], 100 * s["ci"][1], "",
        s["e_p50"], s["ang_p50"], s["t_ms"]))

# 单调性检验（Spearman：步长 vs 单帧 fail）
try:
    from scipy.stats import spearmanr
    xs, ys_ = [], []
    for x in rows:
        for ys in YAW_STEPS:
            c = x["steps"]["y%g" % ys]
            xs.append(ys)
            ys_.append(1.0 if c["e"] - x["base"] > 0.10 else 0.0)
    rho, p = spearmanr(xs, ys_)
    print("\nSpearman(yaw步长, fail) = %+.3f  p=%.2g  （应显著为正：步长越粗越易失败）" % (rho, p))
    summary["_spearman"] = dict(rho=float(rho), p=float(p))
except Exception as e:
    print("spearman 失败:", e)

json.dump(dict(rows=rows, summary=summary, n=n, dmag=DMAG, dyaw=DYAW,
               yaw_steps=YAW_STEPS, corr=(CORR_R, CORR_S)),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d yaw步长" % (n, len(YAW_STEPS)))
