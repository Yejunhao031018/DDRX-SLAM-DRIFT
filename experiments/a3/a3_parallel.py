#!/usr/bin/env python3
"""多起点 ICP 的「并行后真实成本」实测，以及我们方法的并行公平性对照。

动机（自我审查）：主表里多起点 ICP 报 1074 ms（K=15 串行），我们的方法报 60 ms。
但我们的 60 ms 里，KD-tree 查询用了 workers=-1（32 核）；多起点 ICP 的
point_to_plane 是纯 numpy 单核。如果允许把 15 个 ICP 并行到 32 核，
墙钟时间可能降到 ~100 ms，那「15 倍预算」就是不成立的稻草人。

必须实测两件事：
  1) 多起点 ICP 用 multiprocessing 并行后，墙钟是多少？
  2) 我们的方法若限制单核，是否变成劣势（即我们是否依赖多核才赢）？

输出 experiments/a3/a3_parallel.json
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
OUT = "experiments/a3/a3_parallel.json"
NFRAME = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--frames=")), 20))
NPROC = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--proc=")), 16))
ALONG_STEP = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--step=")), 1.5))
ALONG_RNG = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--rng=")), 3.0))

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


def err_against(T_est, T_true):
    return float(np.linalg.norm((np.linalg.inv(T_est) @ T_true)[:3, 3]))


# ---------------------------------------------------------------- 子进程工作体
_G = {}


def _init():
    _G["tree"] = cKDTree(mp25)


def _icp_one(args):
    src, T0 = args
    return ML.point_to_plane(src, mp25, mn25, _G["tree"], T0, max_dist=0.4, iters=30)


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

SEEDS = [(float(a), float(b)) for a in np.arange(-ALONG_RNG, ALONG_RNG + 1e-9, ALONG_STEP)
         for b in [-1.5, 0.0, 1.5]]
D = 2.0

# ---------------------------------------------------------------- 串行基线
t_serial = []
for c in cases:
    T0 = c["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    for a, b in SEEDS:
        Ti = T0.copy()
        Ti[:3, 3] = Ti[:3, 3] + c["h3"] * a + np.array([-c["h3"][1], c["h3"][0], 0.0]) * b
        ML.point_to_plane(c["src"], mp25, mn25, tree25, Ti, max_dist=0.4, iters=30)
    t_serial.append((time.perf_counter() - t) * 1000)
print(f"串行 K={len(SEEDS)}: p50 {np.median(t_serial):.0f} ms", flush=True)

# ---------------------------------------------------------------- 并行
t_par = []
with ProcessPoolExecutor(max_workers=NPROC, initializer=_init) as ex:
    for c in cases:
        T0 = c["Tk"].copy()
        T0[:3, 3] = T0[:3, 3] + c["h3"] * D
        jobs = []
        for a, b in SEEDS:
            Ti = T0.copy()
            Ti[:3, 3] = Ti[:3, 3] + c["h3"] * a + np.array([-c["h3"][1], c["h3"][0], 0.0]) * b
            jobs.append((c["src"], Ti))
        t = time.perf_counter()
        list(ex.map(_icp_one, jobs))
        t_par.append((time.perf_counter() - t) * 1000)
print(f"并行 {NPROC} 进程 K={len(SEEDS)}: p50 {np.median(t_par):.0f} ms", flush=True)

# ---------------------------------------------------------------- 我们的方法：单核 vs 多核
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
    dxs = np.array([c[0] for c in cands])
    dys = np.array([c[1] for c in cands])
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


def apply_cand(T0, dx, dy, dyaw):
    T = T0.copy()
    T[:3, :3] = ML.rot_z(dyaw) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dx, dy, 0.0])
    return T


def ours_time(c, workers):
    T0 = c["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + c["h3"] * D
    t = time.perf_counter()
    dx, dy, dyaw = search_batched(tree25, c["src"], T0, 3.0, 1.0, 6.0, 3.0, workers=workers)
    Tb = apply_cand(T0, dx, dy, dyaw)
    dx, dy, dyaw = search_batched(tree25, c["src"], Tb, 1.0, 0.25, 3.0, 1.5, workers=workers)
    Ts = apply_cand(Tb, dx, dy, dyaw)
    return (time.perf_counter() - t) * 1000, Ts


t38 = [ours_time(c, -1)[0] for c in cases]
t1 = [ours_time(c, 1)[0] for c in cases]
print(f"ours 搜索 32 核: p50 {np.median(t38):.0f} ms ; 单核: p50 {np.median(t1):.0f} ms",
      flush=True)

res = dict(n_frame=len(cases), n_proc=NPROC, K=len(SEEDS), d=D,
           along_step=ALONG_STEP, along_rng=ALONG_RNG,
           serial_ms=float(np.median(t_serial)),
           parallel_ms=float(np.median(t_par)),
           ours_mt_ms=float(np.median(t38)),
           ours_st_ms=float(np.median(t1)),
           speedup=float(np.median(t_serial) / np.median(t_par)),
           ratio_par=float(np.median(t_par) / np.median(t38)),
           ratio_par_st=float(np.median(t_par) / np.median(t1)))
json.dump(res, open(OUT, "w"), indent=1)
print("\n" + "=" * 70)
print(f"多起点ICP K={len(SEEDS)}: 串行 {res['serial_ms']:.0f} ms -> "
      f"并行({NPROC}进程) {res['parallel_ms']:.0f} ms  ({res['speedup']:.1f}x)")
print(f"ours 搜索: 32核 {res['ours_mt_ms']:.0f} ms, 单核 {res['ours_st_ms']:.0f} ms")
print(f"=> 并行多起点 / ours多核 = {res['ratio_par']:.1f}x")
print(f"=> 并行多起点 / ours单核 = {res['ratio_par_st']:.1f}x")
print(f"\n-> {OUT}")
