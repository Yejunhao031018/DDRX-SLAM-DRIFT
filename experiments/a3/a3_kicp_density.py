#!/usr/bin/env python3
"""多起点 ICP 的「密度-成本-成功率」曲线。

背景：a3_baselines.py 里 K=15 的沿航向布种（间距 1.5 m）出现反常：
d=1.5 / 3.0 m（恰好落在格点）失败率 0%，而 d=1.0 / 2.0 m（落在两格点中间）
失败 11/69。失败帧恒为同一批（61,79,82,85,139,160,166,187,268,271,277），
说明多起点 ICP 吃的是「种子恰好对准」的运气，不是恢复能力。

这里把种子间距从 1.5 m 降到 0.5 m，看：
  1) 那 11 帧能否被救回；
  2) 成本涨到多少（每次 ICP ~65 ms，K = 15/21/39）；
  3) 若加密仍救不回，说明这些帧需要的是「细网格连续搜索」而不是「更多起点」。

协议完全同 a3_final_newmetric / a3_baselines：78 帧、69 干净帧、
fail := e-base>0.10、base<0.12。

输出 experiments/a3/a3_kicp_density.json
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

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = "experiments/a3/a3_kicp_density.json"
OFFS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
FAIL_M, BASE_M = 0.10, 0.12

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
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(),
                                  max_dist=0.4, iters=30)
    cases.append(dict(tk=float(tk), sp=sp, base=err_against(Tb0, Tk), src=src,
                      Tk=Tk, h3=np.array([h[0], h[1], 0.0])))
print(f"cases={len(cases)} clean={sum(c['base']<BASE_M for c in cases)}", flush=True)


def multi_start(T0, src, seeds, h3):
    t = time.perf_counter()
    best, best_rms = None, 1e18
    for a, b in seeds:
        Ti = T0.copy()
        Ti[:3, 3] = Ti[:3, 3] + h3 * a + np.array([-h3[1], h3[0], 0.0]) * b
        T_, _, rms_ = ML.point_to_plane(src, mp25, mn25, tree25, Ti,
                                        max_dist=0.4, iters=30)
        if rms_ < best_rms:
            best, best_rms = T_, rms_
    return best, (time.perf_counter() - t) * 1000


# 沿航向间距 / 横向间距
CONFIGS = [
    dict(name="1.5m", along=np.arange(-3.0, 3.0 + 1e-9, 1.5),
         lat=np.array([-1.5, 0.0, 1.5])),
    dict(name="1.0m", along=np.arange(-3.0, 3.0 + 1e-9, 1.0),
         lat=np.array([-1.5, 0.0, 1.5])),
    dict(name="0.5m", along=np.arange(-3.0, 3.0 + 1e-9, 0.5),
         lat=np.array([-1.5, 0.0, 1.5])),
    dict(name="0.5m_lat0.75", along=np.arange(-3.0, 3.0 + 1e-9, 0.5),
         lat=np.array([-1.5, -0.75, 0.0, 0.75, 1.5])),
]

out = []
for cfg in CONFIGS:
    seeds = [(float(a), float(b)) for a in cfg["along"] for b in cfg["lat"]]
    per = {o: [] for o in OFFS}
    times = []
    for c in cases:
        for off in OFFS:
            T0 = c["Tk"].copy()
            T0[:3, 3] = T0[:3, 3] + c["h3"] * off
            if off == 0.0:
                Tp, _, _ = ML.point_to_plane(c["src"], mp25, mn25, tree25,
                                             T0.copy(), max_dist=0.4, iters=30)
                per[off].append((err_against(Tp, c["Tk"]), c["base"], c["tk"]))
                continue
            T_, dt_ = multi_start(T0, c["src"], seeds, c["h3"])
            times.append(dt_)
            per[off].append((err_against(T_, c["Tk"]), c["base"], c["tk"]))
    line = dict(name=cfg["name"], K=len(seeds),
                along_step=float(cfg["along"][1] - cfg["along"][0]),
                lat_step=float(cfg["lat"][1] - cfg["lat"][0]),
                t_ms=float(np.median(times)), per_off={})
    print(f"\n### 种子 {cfg['name']}  K={len(seeds)}  "
          f"{np.median(times):.0f} ms/d>0  ({len(seeds)}×ICP)", flush=True)
    for off in OFFS:
        pairs = [(e, b, tk) for e, b, tk in per[off] if b < BASE_M]
        fails = [e - b > FAIL_M for e, b, _ in pairs]
        line["per_off"][str(off)] = dict(
            fail=float(np.mean(fails)), n=len(pairs),
            fail_tk=[round(tk) for (e, b, tk), f in zip(pairs, fails) if f])
        print(f"  {off:4.1f} m  fail {100*np.mean(fails):5.1f}%  "
              f"({sum(fails)}/{len(fails)})", flush=True)
    line["fail_mean_d_gt0"] = float(np.mean(
        [line["per_off"][str(o)]["fail"] for o in OFFS if o > 0]))
    out.append(line)

print("\n" + "=" * 100)
print("### 多起点 ICP：密度-成本-失败率")
print("=" * 100)
print(f"{'种子':16s} {'K':>4s} {'ms':>6s} "
      + " ".join(f"{o:>5.1f}m" for o in OFFS[1:]) + "   均值")
for z in out:
    print(f"{z['name']:16s} {z['K']:4d} {z['t_ms']:6.0f} "
          + " ".join(f"{100*z['per_off'][str(o)]['fail']:5.1f}%" for o in OFFS[1:])
          + f"  {100*z['fail_mean_d_gt0']:5.1f}%")

json.dump(dict(configs=out, n=len(cases),
               n_clean=int(sum(c["base"] < BASE_M for c in cases)),
               offs=OFFS), open(OUT, "w"), indent=1)
print(f"\n-> {OUT}")
