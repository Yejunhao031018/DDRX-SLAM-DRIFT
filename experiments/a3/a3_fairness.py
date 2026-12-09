#!/usr/bin/env python3
"""同核数、同工作负载的公平对比：ours 搜索 vs 多起点 ICP。

自我审查背景：
  - a3_parallel.json 测出 kICP K=15「串行 1082ms -> 16 进程并行 200ms」；
  - ours 搜索「32 核 15ms、单核 144ms」。
  => 之前论文里「17x / 45x」是「串行 kICP vs 多核 ours」，不对等。

本脚本把两边都放到**同一核数**下测，并同时报「总 CPU 秒」（与核数无关）。
测三档核数：1 / 8 / 16（ours 的 KD-tree 用 workers=N，kICP 用 N 进程）。

输出 experiments/a3/a3_fairness.json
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
OUT = "experiments/a3/a3_fairness.json"
NFRAME = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--frames=")), 10))
CORES = [int(x) for x in next((a.split("=")[1] for a in sys.argv
                               if a.startswith("--cores=")), "1,8,16").split(",")]
STEP = 0.5
RNG = 3.0
D = 2.0

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)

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
print(f"cases={len(cases)}", flush=True)

SEEDS = [(float(a), float(b))
         for a in np.arange(-RNG, RNG + 1e-9, STEP) for b in [-1.5, 0.0, 1.5]]
K = len(SEEDS)
print(f"K={K} (step {STEP}, rng ±{RNG})", flush=True)

# ------------------------------------------------------------ 单次精配
t_one = []
for c in cases:
    T0 = c["Tk"].copy(); T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    ML.point_to_plane(c["src"], mp25, mn25, tree25, T0, max_dist=0.4, iters=30)
    t_one.append((time.perf_counter() - t) * 1000)
single_ms = float(np.median(t_one))
print(f"单次精配 p50 {single_ms:.0f} ms", flush=True)


# ------------------------------------------------------------ ours 搜索
def search_batched(tree, src, T0, rng, step, yaw_rng, yaw_step,
                   sigma=0.5, nscore=200, workers=-1):
    s = src[::max(1, len(src) // nscore)][:nscore]
    M = len(s)
    sigma = max(sigma, 1.5 * step)
    p0 = (T0[:3, :3] @ s.T).T
    t0_ = T0[:3, 3]
    xs = np.arange(-rng, rng + 1e-9, step)
    yaws = np.arange(-yaw_rng, yaw_rng + 1e-9, yaw_step)
    cands = [(dx, dy, dyaw) for dx in xs for dy in xs for dyaw in yaws]
    C = len(cands)
    cs_ = np.cos(np.radians([c[2] for c in cands]))
    sn_ = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    x0 = np.tile(p0[:, 0], C); y0 = np.tile(p0[:, 1], C); z0 = np.tile(p0[:, 2], C)
    cx = np.repeat(cs_, M); sx = np.repeat(sn_, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M)
    P = np.empty((C * M, 3))
    P[:, 0] = x0 * cx - y0 * sx + t0_[0] + ddx
    P[:, 1] = x0 * sx + y0 * cx + t0_[1] + ddy
    P[:, 2] = z0 + t0_[2]
    d, _ = tree.query(P, workers=workers)
    sc_ = np.exp(-(d * d) / (sigma * sigma)).reshape(C, M).sum(1)
    return cands[int(np.argmax(sc_))]


def ours_time(c, workers):
    T0 = c["Tk"].copy(); T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    search_batched(tree25, c["src"], T0, 3.0, 1.0, 6.0, 3.0, workers=workers)
    search_batched(tree25, c["src"], T0, 1.0, 0.25, 3.0, 1.5, workers=workers)
    return (time.perf_counter() - t) * 1000


# ------------------------------------------------------------ kICP 并行
def kicp_time(c, nproc):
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
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=nproc, initializer=_init) as ex:
        list(ex.map(_run_chunk, jobs))
    return (time.perf_counter() - t) * 1000


res = {}
print("\n--- ours 搜索（含粗+细两级）---", flush=True)
for n in CORES:
    ts = [ours_time(c, n) for c in cases]
    res[f"ours_c{n}"] = float(np.median(ts))
    print(f"  workers={n:3d}: p50 {np.median(ts):6.1f} ms", flush=True)

print("\n--- 多起点 ICP K=%d ---" % K, flush=True)
ts = [kicp_time(c, 1) for c in cases]
res["kicp_c1"] = float(np.median(ts))
print(f"  串行:        p50 {np.median(ts):6.1f} ms", flush=True)
for n in [c for c in CORES if c > 1]:
    ts = [kicp_time(c, n) for c in cases]
    res[f"kicp_c{n}"] = float(np.median(ts))
    print(f"  {n:3d} 进程:    p50 {np.median(ts):6.1f} ms", flush=True)

res.update(n_frame=len(cases), K=K, step=STEP, single_ms=single_ms,
           cpu_seconds_ours_search=res.get("ours_c1", float("nan")) / 1000,
           cpu_seconds_kicp=K * single_ms / 1000)
json.dump(res, open(OUT, "w"), indent=1)

print("\n" + "=" * 70)
print(f"K={K}  d=2.0m  单次精配 {single_ms:.0f} ms")
print(f"{'核数':>6s} {'ours搜索':>10s} {'kICP墙钟':>10s} {'kICP/ours':>10s}")
for n in CORES:
    o = res.get(f"ours_c{n}"); k = res.get(f"kicp_c{n}")
    if o and k:
        print(f"{n:6d} {o:9.1f}ms {k:9.1f}ms {k / o:9.1f}x")
print(f"\nkICP 总 CPU {res['cpu_seconds_kicp']:.2f} s = "
      f"{res['cpu_seconds_kicp'] / 0.1:.1f}x 100ms 预算")
print(f"ours 单核搜索 {res.get('ours_c1', float('nan')):.0f} ms")
print(f"-> {OUT}")
