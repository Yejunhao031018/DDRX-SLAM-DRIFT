#!/usr/bin/env python3
"""NDT 基线的参数标定：在 a3 完整协议帧上扫描 NDT 配置，避免用「坏参数」当基线。

动机：主脚本用 min_eig=1e-3 建 NDT 图，d=0.5 m 就 87% 失败。这可能是参数
（协方差正则太弱、体素退化成薄片）而不是 NDT 本身。必须证明「我们已经把
NDT 调到最好」，否则基线不公平。

协议同 a3_final_newmetric / a3_baselines：
  78 帧（i%30==0 且 i>=30）、69 干净帧、fail := e-base>0.10、base<0.12。

输出 experiments/a3/a3_ndt_sweep.json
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
import ndt as NDT

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = "experiments/a3/a3_ndt_sweep.json"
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
print(f"protocol frames={len(frames)}", flush=True)

# 预计算每帧的 src / base / 方向
cases = []
for tk, xyz in frames:
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk)
    sp = float(np.linalg.norm(vv[:2]))
    if len(src) < 150 or sp < 0.5:
        continue
    if sp < 1e-6:
        continue
    h = vv[:2] / sp
    h3 = np.array([h[0], h[1], 0.0])
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(),
                                  max_dist=0.4, iters=30)
    base = err_against(Tb0, Tk)
    cases.append(dict(tk=float(tk), sp=sp, base=base, src=src, Tk=Tk, h3=h3))
print(f"cases={len(cases)}  clean={sum(c['base'] < BASE_M for c in cases)}", flush=True)

CONFIGS = [
    dict(res=0.5, min_eig=1e-3, maha=3.0, dof=None, tag="0.5m/eig1e-3/6dof (主脚本原配置)"),
    dict(res=0.5, min_eig=0.10, maha=3.0, dof=None, tag="0.5m/eig0.10/6dof"),
    dict(res=0.5, min_eig=0.25, maha=3.0, dof=None, tag="0.5m/eig0.25/6dof"),
    dict(res=0.5, min_eig=0.50, maha=3.0, dof=None, tag="0.5m/eig0.50/6dof"),
    dict(res=1.0, min_eig=0.25, maha=3.0, dof=None, tag="1.0m/eig0.25/6dof"),
    dict(res=1.0, min_eig=0.50, maha=3.0, dof=None, tag="1.0m/eig0.50/6dof"),
    dict(res=1.0, min_eig=0.25, maha=3.0, dof=(2, 3, 4), tag="1.0m/eig0.25/3dof"),
    dict(res=1.0, min_eig=0.50, maha=3.0, dof=(2, 3, 4), tag="1.0m/eig0.50/3dof"),
    dict(res=2.0, min_eig=0.50, maha=3.0, dof=None, tag="2.0m/eig0.50/6dof"),
]

rows_out = []
for cfg in CONFIGS:
    t0 = time.perf_counter()
    nm = NDT.NDTMap(raw.copy(), resolution=cfg["res"], min_points=5,
                    min_eig=cfg["min_eig"])
    build_s = time.perf_counter() - t0
    if len(nm.mu_arr) == 0:
        print(f"[skip] {cfg['tag']}: 0 voxels", flush=True)
        continue
    per = {o: [] for o in OFFS}
    times = []
    for c in cases:
        for off in OFFS:
            T0 = c["Tk"].copy()
            T0[:3, 3] = T0[:3, 3] + c["h3"] * off
            t = time.perf_counter()
            T, inl, scr = nm.align(c["src"], T0.copy(), iters=50,
                                   max_rot=0.5, max_t=1.5,
                                   maha_thresh=cfg["maha"], dof=cfg["dof"])
            times.append((time.perf_counter() - t) * 1000)
            per[off].append((err_against(T, c["Tk"]), c["base"]))
    line = dict(tag=cfg["tag"], res=cfg["res"], min_eig=cfg["min_eig"],
                maha=cfg["maha"], dof=("6" if cfg["dof"] is None else "3rz_xy"),
                voxels=int(len(nm.mu_arr)), build_s=float(build_s),
                t_ms=float(np.median(times)), per_off={})
    print(f"\n### {cfg['tag']}  vox={len(nm.mu_arr)}  t={np.median(times):.0f} ms", flush=True)
    for off in OFFS:
        pairs = [(e, b) for e, b in per[off] if b < BASE_M]
        fails = [e - b > FAIL_M for e, b in pairs]
        errs = [e for e, _ in pairs]
        line["per_off"][str(off)] = dict(
            fail=float(np.mean(fails)), err_med=float(np.median(errs)),
            err_p90=float(np.percentile(errs, 90)), n=len(pairs))
        print(f"  {off:4.1f} m  fail {100*np.mean(fails):5.1f}%  "
              f"e_med {np.median(errs):5.2f}  e_p90 {np.percentile(errs,90):6.2f}",
              flush=True)
    # 综合分：d>0 的平均失败率
    line["fail_mean_d_gt0"] = float(np.mean(
        [line["per_off"][str(o)]["fail"] for o in OFFS if o > 0]))
    line["fail_at_1m"] = line["per_off"]["1.0"]["fail"]
    line["fail_at_2m"] = line["per_off"]["2.0"]["fail"]
    rows_out.append(line)

rows_out.sort(key=lambda z: z["fail_mean_d_gt0"])
print("\n" + "=" * 96)
print("### NDT 配置排序（按 d>0 平均失败率）")
print("=" * 96)
for z in rows_out:
    print(f"{z['fail_mean_d_gt0']*100:5.1f}%  {z['tag']:32s}  "
          f"1m {z['per_off']['1.0']['fail']*100:5.1f}%  "
          f"2m {z['per_off']['2.0']['fail']*100:5.1f}%  {z['t_ms']:.0f} ms")

json.dump(dict(configs=rows_out, n=len(cases),
               n_clean=int(sum(c["base"] < BASE_M for c in cases)),
               offs=OFFS), open(OUT, "w"), indent=1)
print(f"\n-> {OUT}")
