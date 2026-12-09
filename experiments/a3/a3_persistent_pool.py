#!/usr/bin/env python3
"""多起点 ICP 的「常驻进程池」公平实现。

上一版 a3_fairness.py 每帧新建 ProcessPoolExecutor，池启动 + worker
重新加载地图树的开销被摊进每一帧（结果：16 进程比 8 进程还慢）。
真实部署会保持池常驻。这里：
  - 进程池创建一次，跨所有帧复用；
  - 报墙钟 p50 与「总 CPU 秒」（K × 单次精配，硬件无关）；
  - 与同核数 ours 搜索对比。

用法： python3 experiments/a3/a3_persistent_pool.py --frames=10 --proc=16 --step=0.5
输出： experiments/a3/a3_persistent_pool.json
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
OUT = "experiments/a3/a3_persistent_pool.json"
NFRAME = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--frames=")), 10))
STEP = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--step=")), 0.5))
RNG = 3.0
NPROC = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--proc=")), 16))
D = 2.0

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
_MAP = (mp25, mn25)          # 供 worker 用（initializer 会重建 tree）

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_ = r[:, 0]; tr = ts_ - ts_[0]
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


_G = {}


def _init(P, N):
    _G["pts"], _G["nrm"] = P, N
    _G["tree"] = cKDTree(P)


def _run_chunk(args):
    src, Ts = args
    best, best_rms = None, 1e18
    for T0 in Ts:
        T_, _, rms_ = ML.point_to_plane(src, _G["pts"], _G["nrm"], _G["tree"],
                                        T0, max_dist=0.4, iters=30)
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
print(f"cases={len(cases)}", flush=True)

SEEDS = [(float(a), float(b))
         for a in np.arange(-RNG, RNG + 1e-9, STEP) for b in [-1.5, 0.0, 1.5]]
K = len(SEEDS)
print(f"K={K}", flush=True)

t_one = []
for c in cases:
    T0 = c["Tk"].copy(); T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    ML.point_to_plane(c["src"], mp25, mn25, tree25, T0, max_dist=0.4, iters=30)
    t_one.append((time.perf_counter() - t) * 1000)
single_ms = float(np.median(t_one))
print(f"单次精配 p50 {single_ms:.0f} ms", flush=True)


def build_jobs(c, nproc):
    T0 = c["Tk"].copy(); T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    chunks = [SEEDS[i::nproc] for i in range(nproc)]
    jobs = []
    for ch in chunks:
        Ts = []
        for a, b in ch:
            Ti = T0.copy()
            Ti[:3, 3] = Ti[:3, 3] + c["h3"] * a + np.array([-c["h3"][1], c["h3"][0], 0.0]) * b
            Ts.append(Ti)
        jobs.append((c["src"], Ts))
    return jobs


# 常驻池，跨帧复用
out = {}
t_warm = time.perf_counter()
with ProcessPoolExecutor(max_workers=NPROC, initializer=_init,
                         initargs=(mp25, mn25)) as ex:
    # 预热：让每个 worker 建好 tree（用第一帧的 jobs 触发全部 worker）
    list(ex.map(_run_chunk, build_jobs(cases[0], NPROC)))
    warm_s = time.perf_counter() - t_warm
    print(f"池冷启+预热 {warm_s * 1000:.0f} ms（一次性）", flush=True)

    ts = []
    for c in cases:
        t = time.perf_counter()
        list(ex.map(_run_chunk, build_jobs(c, NPROC)))
        ts.append((time.perf_counter() - t) * 1000)
    out["wall_ms"] = float(np.median(ts))
    print(f"常驻池 {NPROC} 进程 K={K}: p50 {np.median(ts):.0f} ms "
          f"(min {min(ts):.0f}, max {max(ts):.0f})", flush=True)

out.update(n_frame=len(cases), K=K, step=STEP, n_proc=NPROC, d=D,
           single_ms=single_ms, pool_warm_ms=warm_s * 1000,
           cpu_seconds=K * single_ms / 1000.0,
           budget_ratio_cpu=K * single_ms / 1000.0 / 0.100)
json.dump(out, open(OUT, "w"), indent=1)

print("=" * 66)
print(f"K={K} {NPROC} 进程常驻池: 墙钟 {out['wall_ms']:.0f} ms")
print(f"总 CPU 秒 {out['cpu_seconds']:.2f} s = {out['budget_ratio_cpu']:.1f}x 预算")
print(f"(完美 32 核缩放理论上限 = {out['cpu_seconds'] / 32 * 1000:.0f} ms)")
print(f"-> {OUT}")
