#!/usr/bin/env python3
"""A1-e2：重定位窗口的瓶颈是【平移步长 1.5 m】，不是【yaw 步长】。

## 证据从哪来

a1_yawstep_reloc.py（87 帧，d=2 m，reloc 窗口 ±5 m）测出一个反常事实：

    dyaw = 0（无姿态误差！）时，各档 yaw 步长的失败率分别是
        7.5°→19%   3.75°→19%   2.5°→20%   1.25°→29%

也就是说**在没有 yaw 误差的情况下，这个窗口自己就失败 19%**，而且把
yaw 网格细化反而更差。所以 reloc 窗口的失败不能归给 yaw——必须查平移维。

可疑点：当时部署的 corr_reloc_step = 1.5 m（yaml 旧值，代码默认其实是 0.5），
半步长 0.75 m。而精配的**平移**盆地中位只有 ~0.85 m（a4_robust 的
min(ρ_along, ρ_lat) 的 q50；574 帧里 47% 的帧盆地已小于 0.75 m），0.75 m 的
量化残差吃掉大半盆地。跟踪窗口的平移步长是 0.5 m（半步长 0.25 m），没这问题。

（结论已用在部署上：corr_reloc_step 1.5 → 1.0，见 a1_reloc_transstep.json。）

## 本实验

固定 dyaw = 0（彻底去掉 yaw 变量）、yaw 步长固定 1.25°（最细，yaw 量化可忽略），
只扫平移步长：{1.5, 1.0, 0.5}。

    * 若 1.5→0.5 失败率显著下降 → 平移步长是 reloc 的瓶颈，yaml 该改
    * 若不降 → 另有原因（结构歧义），需撤回

实测（判据取"上界"口径）：1.5 → 29%，1.0 → 8%，0.5 → 6%（但耗时 ×2.5）。
取 1.0。

输出 experiments/a1/a1_reloc_transstep.json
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
OUT = os.environ.get("OUT", "experiments/a1/a1_reloc_transstep.json")
rng = np.random.default_rng(20261222)

CORR_R = 5.0
YAW_R = 15.0
YAW_STEP = 1.25                       # 固定最细，隔离平移维
TRANS_STEPS = [1.5, 1.0, 0.5]
DMAG = 2.0
DYAW = 0.0                            # 关键：无姿态误差
STRIDE = int(os.environ.get("STRIDE", "30"))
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
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


REP = Reporter("A1-e2 reloc 平移步长", total=len(scans))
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
    T0[:3, 3] = Ttrue[:3, 3] + np.array([h[0], h[1], 0.0]) * DMAG

    rec = dict(tk=float(tk), base=float(base), v=sp, cases={})
    for tstep in TRANS_STEPS:
        t = time.perf_counter()
        T, inl, rms, sc, sc0 = ML.correlative_multiscale_align(
            src, mp25, mn25, tree25, T0.copy(),
            corr=(CORR_R, tstep), corr_yaw=(YAW_R, YAW_STEP),
            fine=(0.4, 30), constrain_3dof=True, prefer_init=False)
        rec["cases"]["s%g" % tstep] = dict(
            trans_step=tstep, e=err(T, Ttrue), inl=float(inl), rms=float(rms),
            t=float((time.perf_counter() - t) * 1000))
    rows.append(rec)
    REP.update(si + 1, note="帧 %d base=%.3f" % (len(rows), base))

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
print("\nd=%.1f m，dyaw=0°，yaw 步长固定 %.2f°，只扫平移步长" % (DMAG, YAW_STEP))
print("%-10s %-10s %-22s %-10s %-8s %s" %
      ("平移步长", "半步长", "fail / 95%CI", "err_p50", "inl_p50", "t_ms"))
for tstep in TRANS_STEPS:
    k = "s%g" % tstep
    cs = [x["cases"][k] for x in rows]
    fl = [c["e"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
    s = dict(trans_step=tstep, half_step=tstep / 2.0, n=n,
             fail=float(np.mean(fl)), ci=boot_ci(fl),
             e_p50=float(np.median([c["e"] for c in cs])),
             e_p90=float(np.percentile([c["e"] for c in cs], 90)),
             inl_p50=float(np.median([c["inl"] for c in cs])),
             t_ms=float(np.median([c["t"] for c in cs])))
    summary[k] = s
    print("%-10g %-10.2f %5.0f%% (%3.0f-%3.0f)%8s %6.3f %7.2f %6.1f" % (
        tstep, tstep / 2, 100 * s["fail"], 100 * s["ci"][0], 100 * s["ci"][1], "",
        s["e_p50"], s["inl_p50"], s["t_ms"]))

json.dump(dict(rows=rows, summary=summary, n=n, dmag=DMAG, dyaw=DYAW,
               trans_steps=TRANS_STEPS, yaw_step=YAW_STEP,
               corr_r=CORR_R, yaw_range=YAW_R),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d 平移步长" % (n, len(TRANS_STEPS)))
