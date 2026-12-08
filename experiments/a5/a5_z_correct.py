#!/usr/bin/env python3
"""A5-z4（修正版 a5_z_plane）：用正确的坐标系重算 z_mode 的影响。

上一版 a5_z_plane.py 犯了坐标系错误：
  它把 lidar_poses.txt 当成 T_map_cinit，于是"真值 z"取成了 0..-298，
  并算出 plane 模式灾难性失配 —— 方向对了一半，但对象搞错了。

**正确事实（本脚本用数据重新确立）**：
  - lidar_poses.txt = T_map_body（车体在 map 的位姿），最近地图点距离 <1m 验证。
  - /aft_mapped_to_init = T_cinit_body（LIO 原始输出）。
  - T_map_cinit = T_map_body @ inv(T_cinit_body)，其 z 恒 ≈ 0（实测 -0.06..0.83）。

所以：
  - anchor（T_map_cinit.z = const ≈ 0）是**对的**。
  - plane（T_map_cinit.z = plane_z - T_cb.z）在 T_cb.z 大漂移时是**错的**。
  - 之前写的"必须跟随 LIO z"方向是错的，本脚本纠正。

本脚本对每个扫描帧，用三种 T_map_cinit.z 做 3-DOF 点对面精配，比较 base：
  true : T_map_cinit.z 用 T_map_body @ inv(T_cb) 的真实 z
  anchor: T_map_cinit.z = 0 常数（≈ anchor 行为）
  plane : T_map_cinit.z = plane_z - T_cb.z
判据 fail := base > 0.12（这里 base 就是真值初值下的残差本身）。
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
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print("map vox0.25 = %d" % len(mp25), flush=True)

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

rows = []
for ta, xyz in scans:
    tk = ta - t0
    if tk < 0 or tk > tr[-1]:
        continue
    Tbody = Tbody_at(tk)
    k = int(np.argmin(np.abs(ot - ta)))
    Tcb = od[k][1]
    Ttrue = ML.compose(Tbody, ML.t_inverse(Tcb))   # 正确的 T_map_cinit
    true_tz = float(Ttrue[2, 3])
    zcb = float(Tcb[2, 3])
    # 点云：/cloud_registered 在 cinit 系。src = inv(T_map_cinit) @ xyz = cinit 系
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue

    def refine(tz):
        T0 = Ttrue.copy(); T0[2, 3] = tz
        T, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, T0,
                                        max_dist=0.4, iters=30, dof=(2, 3, 4))
        err = float(np.linalg.norm((T @ np.linalg.inv(Ttrue))[:3, 3]))
        return err, inl, rms

    e_true, i_true, r_true = refine(true_tz)
    e_anch, i_anch, r_anch = refine(0.0)           # anchor: const≈0
    e_plane, i_plane, r_plane = refine(-zcb)       # plane: -T_cb.z
    rows.append(dict(tk=float(tk), true_tz=true_tz, zcb=zcb,
                     e_true=e_true, e_anchor=e_anch, e_plane=e_plane,
                     i_true=i_true, i_anchor=i_anch, i_plane=i_plane))

n = len(rows)
print("可用帧 %d" % n, flush=True)
for key in ["e_true", "e_anchor", "e_plane"]:
    a = np.array([x[key] for x in rows])
    print("%-10s base p50 %.3f p90 %.3f max %.2f, >0.12: %d/%d" % (
        key, np.median(a), np.percentile(a, 90), a.max(), int((a > 0.12).sum()), n))

tz = np.array([x["true_tz"] for x in rows])
print("\nT_map_cinit.z 真值范围: %.2f .. %.2f" % (tz.min(), tz.max()))

from scipy.stats import spearmanr
zcb = np.array([x["zcb"] for x in rows])
ep = np.array([x["e_plane"] for x in rows])
if n > 3:
    rs, ps = spearmanr(np.abs(zcb), ep)
    print("Spearman(|T_cb.z|, plane 下 base) = %.3f (p=%.2g)" % (rs, ps))

json.dump(dict(rows=rows, n=n), open("experiments/a5/a5_z_correct.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_correct.json")
