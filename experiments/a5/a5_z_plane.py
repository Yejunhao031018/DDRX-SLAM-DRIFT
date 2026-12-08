#!/usr/bin/env python3
"""A5-z3：验证"地图 z 漂移 + plane 压平"是不是 A3 高 base 的真因。

假设 H：A3 里 base≥0.12 的 20 帧，不是"LIO 跑飞"，而是
        z_mode(plane, 因为 auto 在这张漂图上退回 plane) 把 T_map_cinit.z
        压到 ~0，而地图真值 z 在 -125..-239，于是点云被放到错误高度，
        3D 最近邻打分崩溃 -> base 高。

检验：对同一帧，用两种 T0 做点对面精配（3-DOF 锁 z），比较 base：
  T0_z_true : T0 = 地图真值 Tk（z = 真值）
  T0_z_plane: T0 = 同 x/y/yaw，但 z 强制成 plane 模式会给出的值
              （plane: T_map_cinit.z = plane_z - T_cb.z，用真实 T_cb 算）
若 H 成立：z_true 下 base 小，z_plane 下 base 大，且差值随地图 z 漂移增大。

同时给"3-DOF vs 放开z(4DOF)"的对比，看精配能不能自己把 z 拉回。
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


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


# odom
bg = rosbag.Bag(BAG)
odom = []
i = 0
scans = []
for topic, m, _ in bg.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
    if topic == "/aft_mapped_to_init":
        p = m.pose.pose.position
        odom.append((m.header.stamp.to_sec(), float(p.z)))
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
odom.sort(key=lambda x: x[0])
ot = np.array([t for t, _ in odom]); oz = np.array([z for _, z in odom])


def tcb_z_at(ta):
    return float(oz[int(np.argmin(np.abs(ot - ta)))])


t0_abs = ts_[0]
plane_z = 0.0
rows = []
for ta, xyz in scans:
    tk = ta - t0_abs
    if tk < 0 or tk > tr[-1]:
        continue
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    gt_z = float(Tk[2, 3])
    tcbz = tcb_z_at(ta)
    plane_tz = plane_z - tcbz          # plane 给 T_map_cinit.z 的值

    # 三种 T0：真值、plane 的 z、以及"真值 xy/yaw + plane z"
    T0_true = Tk.copy()
    T0_plane = Tk.copy(); T0_plane[2, 3] = plane_tz

    def refine(T0, dof, iters=30):
        T, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, T0,
                                        max_dist=0.4, iters=iters, dof=dof)
        return T, inl, rms

    Tt, it, rt = refine(T0_true, (2, 3, 4))
    Tp, ip, rp = refine(T0_plane, (2, 3, 4))
    Tp4, ip4, rp4 = refine(T0_plane, (2, 3, 4, 5))   # 放开 z 平移

    def err_xy(T, ref):
        d = T @ np.linalg.inv(ref)
        return float(np.linalg.norm(d[:3, 3]))   # 3D 平移误差

    base_true = err_xy(Tt, Tk)
    base_plane = err_xy(Tp, Tk)
    base_plane4 = err_xy(Tp4, Tk)
    rows.append(dict(tk=float(tk), gt_z=gt_z, plane_tz=float(plane_tz),
                     z_off=float(abs(plane_tz - gt_z)),
                     base_true=base_true, base_plane=base_plane, base_plane4=base_plane4,
                     inl_true=it, inl_plane=ip, inl_plane4=ip4,
                     rms_true=rt, rms_plane=rp))

n = len(rows)
print("可用帧 %d" % n)
gt = np.array([x["gt_z"] for x in rows])
bt = np.array([x["base_true"] for x in rows])
bp = np.array([x["base_plane"] for x in rows])
bp4 = np.array([x["base_plane4"] for x in rows])
zo = np.array([x["z_off"] for x in rows])

print("\n=== base 对比（3D 平移误差，m）===")
print("%-14s %8s %8s %8s" % ("", "p50", "p90", "max"))
for nm, a in [("真值z", bt), ("plane压平z", bp), ("plane+放开z", bp4)]:
    print("%-14s %8.2f %8.2f %8.2f" % (nm, np.percentile(a, 50), np.percentile(a, 90), a.max()))

print("\n=== 按地图 z 漂移分层 ===")
for lo, hi, lab in [(-10, 10, "z>-10 (近原点)"), (-100, -10, "-100<z<-10"),
                    (-1000, -100, "z<-100 (深漂移)")]:
    m = (gt > lo) & (gt <= hi)
    if m.sum() == 0:
        continue
    print("  %-16s n=%3d  base_true %.2f  base_plane %.2f  base_plane4 %.2f  z_off %.1f"
          % (lab, m.sum(), np.median(bt[m]), np.median(bp[m]), np.median(bp4[m]), np.median(zo[m])))

# 相关性：z 偏差 vs base_plane
if n > 3:
    from scipy.stats import spearmanr, pearsonr
    rs, ps = spearmanr(zo, bp)
    print("\nSpearman(z偏差, base_plane) = %.3f (p=%.2g)" % (rs, ps))

# 关键判定：H 成立要求"真值z下 base 显著小于 plane压平"
print("\n=== 判定 ===")
print("真值z 下 base>0.12 的帧: %d/%d" % (int((bt > 0.12).sum()), n))
print("plane 下 base>0.12 的帧: %d/%d" % (int((bp > 0.12).sum()), n))
print("plane+放开z 下 base>0.12 的帧: %d/%d" % (int((bp4 > 0.12).sum()), n))

json.dump(dict(rows=rows, n=n), open("experiments/a5/a5_z_plane.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_plane.json")
