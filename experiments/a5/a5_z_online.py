#!/usr/bin/env python3
"""A5-z2：线上 z 机制的真实诊断。

起因（推翻上一轮部署判断）：
  a5_z.py 假设"延迟让初值 z 错了，3-DOF 修不回来"。但读线上代码发现，
  _apply_z() 每帧重设 T_map_cinit 的 z，跟踪提交时更是直接
      z_now = state["z_frozen"]; T = T_from_rt(rot_z(yaw), [x, y, z_now])
  —— 配准算出的 z 被显式丢弃。也就是说：
      **线上 z 从来不是配准自由度，而是 z_mode 造出来的。**

  所以真正要问的不是"延迟 dz 修不修得回来"，而是：
      这张图上 z_mode 给的 T_map_cinit.z 与地图真值差多少？
  如果差 >0.25 m，3-DOF 注册（用 T0=state["T"]，z 来自 z_mode）就会
  被 z 误差污染 —— 这才是 z 弱点的真实触发路径。

本脚本不注入任何东西，只对齐真实数据：
  真值  T_map_cinit_true  ← map/lidar_poses.txt（逐帧，就是"把点云对齐到图"的位姿）
  T_cb  T_cinit_body       ← bag 的 /aft_mapped_to_init（LIO 原始输出）

  三种 z_mode 给出的 T_map_cinit.z：
    anchor: const = map_sensor_z - T_cb.z(t_init)   之后恒定
    plane : plane_z - T_cb.z                         每帧
    ground: gz(x,y) + sensor_height - T_cb.z         每帧（需地面网格，用真值近似）
  输出每种模式对 T_map_cinit.z 的绝对偏差分布，以及"偏差 > 阈值"的帧占比。
"""
import numpy as np, os, sys, json, rosbag
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_ = r[:, 0]; tvec = r[:, 1:4]; qq = r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]


def gt_z_at(tk):
    tk = min(max(tk, 0.0), tr[-1])
    return float(cs_t[2](tk))


# 读 bag：T_cb 逐帧 + 每帧 tk（与 a5_z 同口径）
bg = rosbag.Bag(BAG)
odom = []          # (t_abs, T_cb)
scan_t = []        # (t_abs)
i = 0
for topic, m, _ in bg.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
    if topic == "/aft_mapped_to_init":
        p = m.pose.pose.position
        R = Rot.from_quat([m.pose.pose.orientation.x, m.pose.pose.orientation.y,
                           m.pose.pose.orientation.z, m.pose.pose.orientation.w]).as_matrix()
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [p.x, p.y, p.z]
        odom.append((m.header.stamp.to_sec(), T))
    else:
        if i % 30 == 0 and i >= 30:
            scan_t.append(m.header.stamp.to_sec())
        i += 1
bg.close()
odom.sort(key=lambda x: x[0])
ot = np.array([t for t, _ in odom])
ots = np.array([T[2, 3] for _, T in odom])       # T_cb.z 序列
oall = [T for _, T in odom]
print("odom 样本 %d，scan 帧 %d" % (len(odom), len(scan_t)))


def Tcb_at(t_abs):
    k = int(np.argmin(np.abs(ot - t_abs)))
    return oall[k]


t0_abs = ts_[0]
frames = []
for ta in scan_t:
    tk = ta - t0_abs
    Tcb = Tcb_at(ta)
    frames.append(dict(tk=float(tk), gt_z=gt_z_at(tk), tcb_z=float(Tcb[2, 3])))

gt = np.array([f["gt_z"] for f in frames])
print("帧 %d，tk 范围 %.1f..%.1f s" % (len(frames), frames[0]["tk"], frames[-1]["tk"]))
print("真值 T_map_cinit.z 范围 %.1f .. %.1f" % (gt.min(), gt.max()))

# ---- anchor: 首次初始化 z = map_sensor_z - T_cb.z(init)，之后恒定 ----
map_sensor_z = 0.0
z_frozen = map_sensor_z - frames[0]["tcb_z"]
anchor_z = np.array([z_frozen for _ in frames])
# ---- plane: plane_z - T_cb.z，每帧 ----
plane_z = 0.0
plane_z_arr = np.array([plane_z - f["tcb_z"] for f in frames])
# ---- ground: 用真值地面近似（gz = 真值 T_map_cinit.z 的水平邻近... 无地面网格，
#      这里用"真值机体系 z - 雷达高"近似不可得；退而用 anchor 之外的理想情况：
#      假设 ground 完美 = 真值。所以 ground 偏差=0 是上界。显式标注。）
ground_z = gt.copy()

res = {}
for name, arr in [("anchor", anchor_z), ("plane", plane_z_arr), ("ground(理想上界)", ground_z)]:
    d = np.abs(arr - gt)
    res[name] = dict(
        p50=float(np.percentile(d, 50)), p90=float(np.percentile(d, 90)),
        p99=float(np.percentile(d, 99)), max=float(d.max()),
        frac_gt_025=float(np.mean(d > 0.25)),
        frac_gt_050=float(np.mean(d > 0.50)),
        frac_gt_100=float(np.mean(d > 1.0)))

print("\n=== 各种 z_mode 对 T_map_cinit.z 的偏差（相对地图真值）===")
print("%-18s %8s %8s %9s %8s %8s %8s" % ("模式", "p50", "p90", "p99", ">0.25m", ">0.5m", ">1.0m"))
for name, v in res.items():
    print("%-18s %8.2f %8.2f %9.2f %7.0f%% %7.0f%% %7.0f%%" % (
        name, v["p50"], v["p90"], v["p99"],
        v["frac_gt_025"] * 100, v["frac_gt_050"] * 100, v["frac_gt_100"] * 100))

# 分段：前半 vs 后半
n = len(frames)
print("\n=== 分段（anchor 模式）===")
for lo, hi, lab in [(0, n // 2, "前半"), (n // 2, n, "后半")]:
    d = np.abs(anchor_z[lo:hi] - gt[lo:hi])
    print("  %s: 偏差 p50 %.2f p90 %.2f max %.1f" % (
        lab, np.percentile(d, 50), np.percentile(d, 90), d.max()))

json.dump(dict(n=len(frames), res=res,
               gt_z=dict(min=float(gt.min()), max=float(gt.max())),
               tcb_z=dict(min=float(np.min([f["tcb_z"] for f in frames])),
                          max=float(np.max([f["tcb_z"] for f in frames])))),
          open("experiments/a5/a5_z_online.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_online.json")
