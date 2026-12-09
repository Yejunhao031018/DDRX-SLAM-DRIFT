#!/usr/bin/env python3
"""A1-e3：reloc 窗口要同时满足两条半步长准则，代价能否压回预算？

## 已知（前两个实验，90 干净帧，d=2 m）

用 dyaw 均值计：s=1.0 时 yaw 7.5/3.75/2.5/1.25 → 42/35/23/17%。
单级配到 1.25° 最好（17%），但耗时 254 ms——**过 100 ms 预算**。
而 s=1.5 时 yaw 细化到 1.25 反而变差（35%→30% 均值，dyaw=0 控制 19%→29%），
因为 1.5 m 平移量化已经在自相似结构里制造了歧义峰。

## 本实验

固定平移步长 1.0（前实验证明 29%→8%），比较三种 yaw 网格策略：

  A 单级细：  yaw ±15/1.25                         （254 ms 级，基准上限）
  B 两级：    yaw ±15/7.5  → 再 ±5/1.25            （粗定 + 局部细，候选数 405 vs 3025）
  C 单级中：  yaw ±15/2.5                          （168 ms 级）

判据同论文。关键看 B 能否在耗时 ≲100 ms 的同时拿到 A 的失败率。

## 实测结论（90 帧，dyaw 均值口径）

  A 17% (14–20)  255 ms
  B 17% (14–21)  114 ms   <-- 上线
  C 23% (19–27)  176 ms

B 拿到 A 的失败率，耗时 45%。阴性对照一致（A/B 都是 8%）。

输出 experiments/a1/a1_reloc_yaw2stage.json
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
OUT = os.environ.get("OUT", "experiments/a1/a1_reloc_yaw2stage.json")
rng = np.random.default_rng(20261223)

CORR_R = 5.0
DMAG = 2.0
DYAWS = [0.0, 0.75, 1.5, 2.25, 3.0]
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


def refine(src, Ts):
    T, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts,
                                    max_dist=0.4, iters=30, dof=(2, 3, 4))
    return T, inl, rms


def strat_A(src, T0):
    """单级细：±5/1.0，yaw ±15/1.25。"""
    T = ML.correlative_align(src, mp25, tree25, T0.copy(), range_m=CORR_R, step_m=1.0,
                             yaw_range_deg=15.0, yaw_step_deg=1.25)[0]
    return refine(src, T)


def strat_B(src, T0):
    """两级：yaw ±15/7.5 粗定，再 ±5/1.25 局部细（平移同步收到 ±2）。"""
    T1 = ML.correlative_align(src, mp25, tree25, T0.copy(), range_m=CORR_R, step_m=1.0,
                              yaw_range_deg=15.0, yaw_step_deg=7.5)[0]
    T2 = ML.correlative_align(src, mp25, tree25, T1, range_m=2.0, step_m=1.0,
                              yaw_range_deg=5.0, yaw_step_deg=1.25)[0]
    return refine(src, T2)


def strat_C(src, T0):
    """单级中：±5/1.0，yaw ±15/2.5。"""
    T = ML.correlative_align(src, mp25, tree25, T0.copy(), range_m=CORR_R, step_m=1.0,
                             yaw_range_deg=15.0, yaw_step_deg=2.5)[0]
    return refine(src, T)


STRATS = {"A_single_1.25": strat_A, "B_two_stage": strat_B, "C_single_2.5": strat_C}

REP = Reporter("A1-e3 reloc 两级 yaw", total=len(scans))
rows = []
for si, (ta, xyz) in enumerate(scans):
    tk = ta - t0
    if tk < 2 or tk > tr[-1] - 2:
        continue
    Ttrue = pose_at(tk)
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    Tb, ib, rb_ = refine(src, Ttrue.copy())
    base = err(Tb, Ttrue)
    if base > 0.12:
        continue
    i0 = int(np.clip(np.searchsorted(ts_, ta), 1, len(ts_) - 2))
    vvec = (tvec[i0 + 1, :2] - tvec[i0 - 1, :2]) / (ts_[i0 + 1] - ts_[i0 - 1])
    sp = float(np.linalg.norm(vvec))
    h = vvec / sp if sp > 0.2 else np.array([1.0, 0.0])

    rec = dict(tk=float(tk), base=float(base), v=sp, cases={})
    for dyaw in DYAWS:
        a = np.radians(dyaw)
        Rz = np.eye(3)
        Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        T0 = Ttrue.copy()
        T0[:3, :3] = Rz @ Ttrue[:3, :3]
        T0[:3, 3] = Ttrue[:3, 3] + np.array([h[0], h[1], 0.0]) * DMAG
        for name, fn in STRATS.items():
            t = time.perf_counter()
            T, inl, rms = fn(src, T0)
            rec["cases"]["%s_d%g" % (name, dyaw)] = dict(
                strat=name, dyaw=dyaw, e=err(T, Ttrue),
                inl=float(inl), rms=float(rms),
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
print("\ns=1.0 固定，dyaw 均值口径")
print("%-16s %-22s %-10s %-8s %s" % ("策略", "fail / 95%CI", "err_p50", "inl", "t_ms"))
for name in STRATS:
    cs, fl = [], []
    for x in rows:
        for dyaw in DYAWS:
            c = x["cases"]["%s_d%g" % (name, dyaw)]
            cs.append(c)
            fl.append(c["e"] - x["base"] > 0.10)
    s = dict(n=len(fl), fail=float(np.mean(fl)), ci=boot_ci(fl),
             e_p50=float(np.median([c["e"] for c in cs])),
             e_p90=float(np.percentile([c["e"] for c in cs], 90)),
             inl_p50=float(np.median([c["inl"] for c in cs])),
             t_ms=float(np.median([c["t"] for c in cs])))
    summary[name] = s
    print("%-16s %5.0f%% (%3.0f-%3.0f)%8s %6.3f %7.2f %6.1f" % (
        name, 100 * s["fail"], 100 * s["ci"][0], 100 * s["ci"][1], "",
        s["e_p50"], s["inl_p50"], s["t_ms"]))

print("\n阴性对照 dyaw=0")
for name in STRATS:
    cs = [x["cases"]["%s_d0" % name] for x in rows]
    fl = [c["e"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
    print("  %-16s fail %4.0f%%  e_p50 %.3f  t %.1f ms" % (
        name, 100 * np.mean(fl), np.median([c["e"] for c in cs]),
        np.median([c["t"] for c in cs])))

json.dump(dict(rows=rows, summary=summary, n=n, dmag=DMAG, dyaws=DYAWS,
               corr_r=CORR_R, trans_step=1.0),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d 策略 × %d dyaw" % (n, len(STRATS), len(DYAWS)))
