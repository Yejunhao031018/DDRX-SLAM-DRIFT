#!/usr/bin/env python3
"""A3-metric：核查 a3_final 的误差度量与大主表是否受"杠杆放大"影响。

## 问题

a3_final.py 用
        e = || (T_est @ inv(T_true))[:3,3] ||
把误差写在【世界系】上。当位姿离地图原点数百米时（本 bag xy 最大 340 m），
一个 0.05° 的姿态残差会经杠杆臂放大成 0.3 m 的假"位移"。点云实际被挪了
多远应该用【本体系】的相对位姿：
        ΔT = inv(T_est) @ T_true ,  e = ||ΔT[:3,3]||
这是同一对位姿的"传感器自身位移"，与世界原点无关。

（同一个坑本轮在 A1 里踩过：8–12 m/s 档曾算出 20 m 的荒谬误差。）

## 本脚本

在 a3_final 同一批帧、同一组偏移上，重算三种组合：
  * metric = old (T·inv(Ttrue)) / new (inv(T)·Ttrue)
  * dof    = 6-DOF（a3_final 实际用的）/ 3-DOF（部署实际用的）
只替换度量与自由度，搜索逻辑完全复用线上 ML.correlative_multiscale_align
与 ML.point_to_plane，保证可比。

判据不变：fail := e − base > 0.10 m，base 用同口径（同 metric、同 dof）。
输出 experiments/a3/a3_metric.json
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
        def __init__(self, *a, **k):
            pass
        def update(self, *a, **k):
            pass
        def log(self, *a, **k):
            pass
        def done(self, *a, **k):
            pass


MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = "experiments/a3/a3_metric.json"
SEED = 20261211
rng = np.random.default_rng(SEED)

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50)
tree50 = cKDTree(mp50)
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print("map vox0.50=%d vox0.25=%d" % (len(mp50), len(mp25)), flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1] - e)
    return (np.array([c(tk + e) for c in cs_t]) - np.array([c(tk - e) for c in cs_t])) / (2 * e)


bg = rosbag.Bag(BAG)
frames = []
i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 30 == 0 and i >= 30:
        n, ps = m.width * m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields],
                       "formats": ["<f4"] * len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec() - ts_[0], xyz))
    i += 1
bg.close()
print("frames=%d" % len(frames), flush=True)


def metric(T, ref, kind):
    if kind == "old":
        return float(np.linalg.norm((T @ np.linalg.inv(ref))[:3, 3]))
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


def refine(src, T0, dof):
    T, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, T0.copy(),
                                    max_dist=0.4, iters=30, dof=dof)
    return T, inl, rms


def ours(src, T0, dof):
    T, inl, rms, sc, sc0 = ML.correlative_multiscale_align(
        src, mp25, mn25, tree25, T0.copy(),
        corr=(3.0, 1.0), corr_yaw=(6.0, 3.0), fine=(0.4, 30),
        constrain_3dof=(dof is not None), prefer_init=False)
    return T, inl, rms


OFFS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
DOFS = {"6dof": None, "3dof": (2, 3, 4)}
METRICS = ("old", "new")

REP = Reporter("A3-metric 度量核查", total=len(frames))
res = []
for tki, (tk, xyz) in enumerate(frames):
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk)
    sp = float(np.linalg.norm(vv[:2]))
    if len(src) < 150 or sp < 0.5:
        REP.update(tki + 1, note="跳过 tk=%.0f" % tk)
        continue
    h = vv[:2] / sp
    h3 = np.array([h[0], h[1], 0.0])
    rec = {"tk": float(tk), "sp": float(sp), "n": int(len(src)), "runs": {}}
    for dname, dof in DOFS.items():
        Tb0, _, _ = refine(src, Tk, dof)
        for mkind in METRICS:
            base = metric(Tb0, Tk, mkind)
            rec["runs"]["%s|base|%s" % (dname, mkind)] = base
            if base > 0.12:
                continue
            for off in OFFS:
                T0 = Tk.copy()
                T0[:3, 3] = T0[:3, 3] + h3 * off
                Tp, _, _ = refine(src, T0, dof)
                Tm, _, _ = ours(src, T0, dof)
                key = "%s|%s|%g" % (dname, mkind, off)
                rec["runs"][key] = dict(pure=metric(Tp, Tk, mkind),
                                        ours=metric(Tm, Tk, mkind))
    res.append(rec)
    REP.update(tki + 1, note="帧 %d tk=%.0f v=%.1f" % (len(res), tk, sp))
    print("  帧 %d/%d tk=%.0f v=%.1f" % (len(res), len(frames), tk, sp), flush=True)

n = len(res)
print("\n可用帧 %d" % n, flush=True)


def boot_ci(flags, B=2000):
    a = np.array(flags, float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(a), (B, len(a)))
    m = a[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {}
for dname in DOFS:
    for mkind in METRICS:
        print("\n--- dof=%s metric=%s ---" % (dname, mkind))
        print("%6s | %-20s | %-20s" % ("offset", "pure fail / err_med", "ours fail / err_med"))
        for off in OFFS:
            key = "%s|%s|%g" % (dname, mkind, off)
            cs = [(x["runs"][key], x["runs"]["%s|base|%s" % (dname, mkind)])
                  for x in res if key in x["runs"]]
            if not cs:
                continue
            pf = [c[0]["pure"] - c[1] > 0.10 for c in cs]
            of = [c[0]["ours"] - c[1] > 0.10 for c in cs]
            pe = np.array([c[0]["pure"] for c in cs])
            oe = np.array([c[0]["ours"] for c in cs])
            s = dict(dof=dname, metric=mkind, offset=off, n=len(cs),
                     pure_fail=float(np.mean(pf)), pure_ci=boot_ci(pf),
                     ours_fail=float(np.mean(of)), ours_ci=boot_ci(of),
                     pure_err_med=float(np.median(pe)),
                     ours_err_med=float(np.median(oe)),
                     pure_err_p90=float(np.percentile(pe, 90)),
                     ours_err_p90=float(np.percentile(oe, 90)))
            summary[key] = s
            print("%6g | %4.0f%% (%2.0f-%2.0f) %.3f | %4.0f%% (%2.0f-%2.0f) %.3f"
                  % (off, 100 * s["pure_fail"], 100 * s["pure_ci"][0],
                     100 * s["pure_ci"][1], s["pure_err_med"],
                     100 * s["ours_fail"], 100 * s["ours_ci"][0],
                     100 * s["ours_ci"][1], s["ours_err_med"]))

# 旧 vs 新度量在同一 (dof, offset) 上逐帧配对差
print("\n" + "=" * 80)
print("### 度量影响（6-DOF，同一帧同一结果，只换度量）")
print("=" * 80)
for off in OFFS:
    diffs = []
    for x in res:
        a = x["runs"].get("6dof|old|%g" % off)
        b = x["runs"].get("6dof|new|%g" % off)
        if a and b:
            diffs.append(a["pure"] - b["pure"])
    if diffs:
        d = np.array(diffs)
        print("  offset %.1f m: old-new = p50 %+.3f p90 %+.3f max %+.2f m"
              % (off, np.median(d), np.percentile(d, 90), d.max()))

json.dump(dict(rows=res, summary=summary, n=n, offs=OFFS, dofs=list(DOFS)),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × 2 dof × 2 metric" % n)
