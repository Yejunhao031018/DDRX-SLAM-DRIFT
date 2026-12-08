#!/usr/bin/env python3
"""A5-z5：验证「z_mode 改成 anchor + 搜索加 z 维」能否把剩余坏帧救回来。

背景（§17.8 修正后的事实）：
  - T_map_cinit = T_map_body @ inv(T_cb)，其 z 真值恒 ≈0（-0.84..1.00）。
  - anchor 锁 T_map_cinit.z=const≈0 → 92 帧里 19 帧 base>0.12。
  - plane 锁机体系高度 = -T_cb.z → 84/92 帧坏（灾难）。
  - z_mode=auto 在这张图上恰好退回 plane → 这就是 A3 高 base 的真因。

本实验回答：把 auto 改成退回 anchor 后，剩下的 19 个坏帧，
  加一维 z 搜索（±1 m）能不能救回来？

三种配置（每帧同一 src、同一 map，只改 T0 / 搜索）：
  A  anchor 先验（T.z=0）+ 3-DOF 精配，不搜索        ← 修 auto 后的基线
  B  anchor 先验 + z 搜索 ±1/0.5 + 3-DOF 精配        ← 本实验要验证的方案
  C  真值 z 先验 + 3-DOF 精配                          ← 上界（oracle）
判据 fail := base > 0.12，base = 3D 平移误差相对真值。
"""
import numpy as np, os, sys, json, rosbag
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50); tree50 = cKDTree(mp50)          # 搜索用
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)                                                 # 精配用
print("map vox0.50=%d vox0.25=%d" % (len(mp50), len(mp25)), flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_ = r[:, 0]; tvec = r[:, 1:4]; qq = r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]


def Tbody_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


bg = rosbag.Bag(BAG)
od = []; scans = []; i = 0
for topic, m, _ in bg.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
    if topic == "/aft_mapped_to_init":
        p = m.pose.pose.position; T = np.eye(4)
        T[:3, :3] = Rot.from_quat([m.pose.pose.orientation.x, m.pose.pose.orientation.y,
                                   m.pose.pose.orientation.z, m.pose.pose.orientation.w]).as_matrix()
        T[:3, 3] = [p.x, p.y, p.z]
        od.append((m.header.stamp.to_sec(), T))
    else:
        if i % 30 == 0 and i >= 30:
            n, ps = m.width * m.height, m.point_step
            dt = np.dtype({"names": [f.name for f in m.fields],
                           "formats": ["<f4"] * len(m.fields),
                           "offsets": [f.offset for f in m.fields], "itemsize": ps})
            rb = np.frombuffer(m.data, dtype=dt, count=n)
            xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
            xyz = xyz[np.isfinite(xyz).all(1)]
            scans.append((m.header.stamp.to_sec(), xyz))
        i += 1
bg.close()
od.sort(key=lambda x: x[0]); ot = np.array([t for t, _ in od])
t0 = ts_[0]


def err(T, ref):
    return float(np.linalg.norm((T @ np.linalg.inv(ref))[:3, 3]))


rows = []
for ta, xyz in scans:
    tk = ta - t0
    if tk < 0 or tk > tr[-1]:
        continue
    Tbody = Tbody_at(tk)
    k = int(np.argmin(np.abs(ot - ta)))
    Tcb = od[k][1]
    Ttrue = ML.compose(Tbody, ML.t_inverse(Tcb))       # 真值 T_map_cinit
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue

    # A: anchor 先验(z=0) + 3DOF 精配
    T0 = Ttrue.copy(); T0[2, 3] = 0.0
    Ta, ia, _ = ML.point_to_plane(src, mp25, mn25, tree25, T0.copy(),
                                  max_dist=0.4, iters=30, dof=(2, 3, 4))
    eA = err(Ta, Ttrue)

    # B: anchor 先验 + z 搜索 ±1/0.5 + 3DOF 精配
    #    搜索用 0.5 图（无 normals），精配用 0.25 图（有 normals），与线上 on_scan 同构
    Tcorr, _, _, _ = ML.correlative_align(
        src, mp50, tree50, T0.copy(),
        range_m=3.0, step_m=1.0, yaw_range_deg=6.0, yaw_step_deg=3.0,
        z_range_m=1.0, z_step_m=0.5)
    Tb, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tcorr,
                                 max_dist=0.4, iters=30, dof=(2, 3, 4))
    eB = err(Tb, Ttrue)

    # D: anchor 先验 + 精配放开 z（dof=(2,3,4,5)，yaw+xyz）——零额外搜索成本
    Td, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, T0.copy(),
                                 max_dist=0.4, iters=30, dof=(2, 3, 4, 5))
    eD = err(Td, Ttrue)

    # E: anchor 先验 + z 细搜索 0.1 步长 + 3DOF 精配
    Tcorr2, _, _, _ = ML.correlative_align(
        src, mp50, tree50, T0.copy(),
        range_m=3.0, step_m=1.0, yaw_range_deg=6.0, yaw_step_deg=3.0,
        z_range_m=1.0, z_step_m=0.1)
    Te, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tcorr2,
                                 max_dist=0.4, iters=30, dof=(2, 3, 4))
    eE = err(Te, Ttrue)

    # C: 真值 z 先验（oracle 上界）
    Tc0 = Ttrue.copy()
    Tc, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tc0.copy(),
                                 max_dist=0.4, iters=30, dof=(2, 3, 4))
    eC = err(Tc, Ttrue)

    rows.append(dict(tk=float(tk), true_tz=float(Ttrue[2, 3]),
                     eA=eA, eB=eB, eC=eC, eD=eD, eE=eE, iA=ia))

n = len(rows)
print("\n可用帧 %d" % n, flush=True)
THR = 0.12
for nm, key in [("A anchor+3DOF(不搜索)", "eA"),
                ("B anchor+z搜索±1/0.5", "eB"),
                ("D anchor+精配放开z(4DOF)", "eD"),
                ("E anchor+z细搜±1/0.1", "eE"),
                ("C 真值z(oracle)", "eC")]:
    a = np.array([x[key] for x in rows])
    print("%-26s base p50 %.3f p90 %.3f max %.2f | >0.12: %d/%d (%.0f%%)"
          % (nm, np.median(a), np.percentile(a, 90), a.max(),
             int((a > THR).sum()), n, 100 * np.mean(a > THR)))

eA = np.array([x["eA"] for x in rows]); eB = np.array([x["eB"] for x in rows])
badA = eA > THR
print("\nA 的坏帧 %d 个，其中 B 救回 %d 个" % (badA.sum(), int((badA & (eB <= THR)).sum())))
rescue = badA & (eB <= THR)
if rescue.any():
    print("  被救帧的 true_tz:", np.round(np.array([x["true_tz"] for x in rows])[rescue], 2))
still = badA & (eB > THR)
if still.any():
    print("  B 仍坏帧的 true_tz:", np.round(np.array([x["true_tz"] for x in rows])[still], 2))

json.dump(dict(rows=rows, n=n), open("experiments/a5/a5_z_fix.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_fix.json")
