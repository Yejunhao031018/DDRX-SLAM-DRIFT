#!/usr/bin/env python3
"""多起点 ICP 的公平并行实现：按「块」分发种子，src 每 worker 只传一次。

前一版 a3_parallel.py 把 (src, T0) 逐个提交给 ProcessPoolExecutor，
src 点云被 pickle 了 K 次（K=39 时 39 次），并行开销被严重放大——
这是对基线的反向 strawman。这里改成：
  - 把 K 个种子切成 nproc 块；
  - 每个 worker 一次拿到 (src, [T0...])，src 只 pickle 一次；
  - worker 内部串行跑这一块的 ICP，返回 (rms, T)。

同时报「总 CPU 秒」（= K × 单次精配），这是与硬件核数无关的诚实成本。

用法： python3 experiments/a3/a3_parallel_fair.py --frames=10 --proc=16 --step=0.5
输出： experiments/a3/a3_parallel_k39_fair.json （step 决定文件名后缀）
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rosbag
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, "src/lidar_localization/scripts")
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"

NFRAME = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--frames=")), 10))
NPROC = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--proc=")), 16))
STEP = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--step=")), 0.5))
RNG = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--rng=")), 3.0))
OUT = f"experiments/a3/a3_parallel_s{STEP}_fair.json"

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_ = r[:, 0]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, r[:, 1:4][:, i]) for i in range(3)]
rv = Rot.from_quat(r[:, 4:8]).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1] - e)
    return (np.array([c(tk + e) for c in cs_t]) -
            np.array([c(tk - e) for c in cs_t])) / (2 * e)


# ------------------------------------------------ worker：一块种子
_G = {}


def _init():
    _G["tree"] = cKDTree(mp25)


def _run_chunk(args):
    src, Ts = args
    best, best_rms = None, 1e18
    for T0 in Ts:
        T_, _, rms_ = ML.point_to_plane(src, mp25, mn25, _G["tree"], T0,
                                        max_dist=0.4, iters=30)
        if rms_ < best_rms:
            best, best_rms = T_, rms_
    return best, best_rms


print("reading bag ...", flush=True)
frames = []
bg = rosbag.Bag(BAG)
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

cases = []
for tk, xyz in frames:
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk)
    sp = float(np.linalg.norm(vv[:2]))
    if len(src) < 150 or sp < 0.5:
        continue
    h = vv[:2] / sp
    cases.append(dict(tk=float(tk), src=src, Tk=Tk,
                      h3=np.array([h[0], h[1], 0.0])))
    if len(cases) >= NFRAME:
        break
print(f"cases={len(cases)}  seeds_step={STEP} rng=±{RNG}", flush=True)

ALONG = np.arange(-RNG, RNG + 1e-9, STEP)
LAT = np.array([-1.5, 0.0, 1.5])
SEEDS = [(float(a), float(b)) for a in ALONG for b in LAT]
K = len(SEEDS)
print(f"K={K}", flush=True)

D = 2.0

# ------------------------------------------------ 单次精配成本（用于 CPU 秒）
t_one = []
for c in cases:
    T0 = c["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    ML.point_to_plane(c["src"], mp25, mn25, tree25, T0, max_dist=0.4, iters=30)
    t_one.append((time.perf_counter() - t) * 1000)
t_one_med = float(np.median(t_one))
print(f"单次精配 p50 {t_one_med:.0f} ms", flush=True)

# ------------------------------------------------ 串行
t_serial = []
for c in cases:
    T0 = c["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    for a, b in SEEDS:
        Ti = T0.copy()
        Ti[:3, 3] = (Ti[:3, 3] + c["h3"] * a
                     + np.array([-c["h3"][1], c["h3"][0], 0.0]) * b)
        ML.point_to_plane(c["src"], mp25, mn25, tree25, Ti, max_dist=0.4, iters=30)
    t_serial.append((time.perf_counter() - t) * 1000)
print(f"串行 K={K}: p50 {np.median(t_serial):.0f} ms", flush=True)

# ------------------------------------------------ 并行（按块，src 每 worker 一次）
chunks = [SEEDS[i::NPROC] for i in range(NPROC)]
t_par = []
with ProcessPoolExecutor(max_workers=NPROC, initializer=_init) as ex:
    for c in cases:
        T0 = c["Tk"].copy()
        T0[:3, 3] = T0[:3, 3] + c["h3"] * D
        jobs = []
        for ch in chunks:
            Ts = []
            for a, b in ch:
                Ti = T0.copy()
                Ti[:3, 3] = (Ti[:3, 3] + c["h3"] * a
                             + np.array([-c["h3"][1], c["h3"][0], 0.0]) * b)
                Ts.append(Ti)
            jobs.append((c["src"], Ts))
        t = time.perf_counter()
        list(ex.map(_run_chunk, jobs))
        t_par.append((time.perf_counter() - t) * 1000)
print(f"并行{NPROC}进程(按块) K={K}: p50 {np.median(t_par):.0f} ms", flush=True)

res = dict(n_frame=len(cases), n_proc=NPROC, K=K, d=D,
           along_step=STEP, along_rng=RNG,
           single_ms=t_one_med,
           serial_ms=float(np.median(t_serial)),
           parallel_ms=float(np.median(t_par)),
           cpu_seconds=K * t_one_med / 1000.0,
           speedup=float(np.median(t_serial) / np.median(t_par)),
           budget_ratio_par=float(np.median(t_par) / 100.0),
           budget_ratio_cpu=float(K * t_one_med / 1000.0 / 0.100))
json.dump(res, open(OUT, "w"), indent=1)
print("=" * 68)
print(f"K={K}  d=2.0m")
print(f"  单次精配          {t_one_med:7.0f} ms")
print(f"  串行              {res['serial_ms']:7.0f} ms")
print(f"  并行{NPROC}进程(按块)  {res['parallel_ms']:7.0f} ms  "
      f"({res['speedup']:.1f}x)")
print(f"  总 CPU 秒         {res['cpu_seconds']:7.2f} s   "
      f"= {res['budget_ratio_cpu']:.1f}x 预算")
print(f"-> {OUT}")
