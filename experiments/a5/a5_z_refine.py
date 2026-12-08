#!/usr/bin/env python3
"""A5-z6：验证线上 z_mode=refine 路径（端到端用 map_localizer 真实函数）。

不复制逻辑，直接调：
  - ML.correlative_multiscale_align(... fine_dof=(2,3,4,5) if refine)
  - ML._apply_z(..., z_mode="refine", refine_z_max=1.0)

逐帧流程模拟 on_scan 跟踪提交：
  T0 = 真值位姿但 z 置 0（模拟 anchor 先验，因为 T_map_cinit.z 真值本就≈0）
  配准 → 精配（refine 时放开 z）→ 用 KF 的 xy/yaw + 精配 z → _apply_z 门控
  与真值比 3D 平移误差。

对照：
  anchor : z_mode=anchor，精配 3-DOF（当前线上默认的"正确"基线，19/92 坏）
  refine : z_mode=refine，精配放开 z + _apply_z 采纳（本次新增）
  plane  : z_mode=plane（旧 auto 的坏退回，84/92 坏）
  oracle : 真值 z 先验（上界）
"""
import numpy as np, os, sys, json, math, rosbag
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50); tree50 = cKDTree(mp50)
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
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
REFINE_Z_MAX = 1.0


def err(T, ref):
    return float(np.linalg.norm((T @ np.linalg.inv(ref))[:3, 3]))


def run_frame(src, Ttrue, Tcb, T0, z_mode, fine_dof):
    """模拟线上：相关搜索(锁z) + 精配(fine_dof) + KF只取xy/yaw + _apply_z。"""
    Tcorr, _, _, _ = ML.correlative_align(
        src, mp50, tree50, T0.copy(),
        range_m=1.0, step_m=0.5, yaw_range_deg=5.0, yaw_step_deg=2.5)
    Tnew, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tcorr,
                                   max_dist=0.4, iters=30, dof=fine_dof)
    # KF 只吃 xy/yaw（与线上一致），z 交给 _apply_z
    z_now = float(Tnew[2, 3]) if z_mode == "refine" else float(T0[2, 3])
    Tkf = ML.T_from_rt(ML.rot_z(math.degrees(ML.yaw_of(Tnew))),
                       [Tnew[0, 3], Tnew[1, 3], z_now])
    Tkf, _ = ML._apply_z(Tkf, Tcb, T0[2, 3], None, 0.0, z_mode, 0.0, 0.0,
                         refine_z_max=REFINE_Z_MAX)
    return err(Tkf, Ttrue)


rows = []
for ta, xyz in scans:
    tk = ta - t0
    if tk < 0 or tk > tr[-1]:
        continue
    Tbody = Tbody_at(tk)
    k = int(np.argmin(np.abs(ot - ta)))
    Tcb = od[k][1]
    Ttrue = ML.compose(Tbody, ML.t_inverse(Tcb))
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    T0 = Ttrue.copy(); T0[2, 3] = 0.0          # anchor 先验：z=0
    T0o = Ttrue.copy()                          # oracle：z=真值

    e_anchor = run_frame(src, Ttrue, Tcb, T0, "anchor", (2, 3, 4))
    e_refine = run_frame(src, Ttrue, Tcb, T0, "refine", (2, 3, 4, 5))
    e_plane = run_frame(src, Ttrue, Tcb, T0, "plane", (2, 3, 4))
    e_oracle = run_frame(src, Ttrue, Tcb, T0o, "anchor", (2, 3, 4))
    rows.append(dict(tk=float(tk), true_tz=float(Ttrue[2, 3]),
                     e_anchor=e_anchor, e_refine=e_refine,
                     e_plane=e_plane, e_oracle=e_oracle))

n = len(rows); THR = 0.12
print("\n可用帧 %d（z_mode=refine 端到端验证）" % n, flush=True)
for nm, key in [("anchor (当前正确基线)", "e_anchor"),
                ("refine (本次新增)", "e_refine"),
                ("plane (旧 auto 坏退回)", "e_plane"),
                ("oracle (真值z上界)", "e_oracle")]:
    a = np.array([x[key] for x in rows])
    print("%-24s base p50 %.3f p90 %.3f max %.2f | >0.12: %d/%d (%.0f%%)"
          % (nm, np.median(a), np.percentile(a, 90), a.max(),
             int((a > THR).sum()), n, 100 * np.mean(a > THR)))

json.dump(dict(rows=rows, n=n, refine_z_max=REFINE_Z_MAX),
          open("experiments/a5/a5_z_refine.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_refine.json")
