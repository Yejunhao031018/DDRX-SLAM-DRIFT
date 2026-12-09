#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A6-d：端到端回放验证 —— 用 loc_robust 真实 bag + 对应地图，按
【部署门控逻辑】逐帧跑，统计各状态占比，确认新阈值不误伤。

## 与前面实验的区别

  out_of_map_calib  -> 真值位姿下的 inlier（不跑 matcher）
  tracking_sim      -> matcher 收敛，但输入是"单帧点云 + 人为扰动"
  本实验            -> 真实 LIO 点云(/cloud_registered) + 真实 odom 轨迹 +
                       部署的 correlative matcher + 部署门控判定，逐帧状态机

地图 loc_robust_1123_222906 与 loc_robust.bag 同会话（22:29:06 / 22:29:35）。
所以这是"图内正样本"，用来验证**新门控不误伤**（而不是测精度，精度是自证的）。

判据：图内序列 TRACKING 占比应接近 100%，OUT_OF_MAP 应 ~0。

用法：
  python3 experiments/a6/e2e_gate_replay.py --limit 60
"""
from __future__ import print_function
import os, sys, json, math, argparse
import numpy as np

WS = "/home/yjh/fast_livo2_ws"
sys.path.insert(0, os.path.join(WS, "src/lidar_localization/scripts"))
import map_localizer as M
from scipy.spatial import cKDTree


def load_map(map_dir, voxel=0.25):
    raw = M.read_pcd_xyz(os.path.join(map_dir, "all_downsampled_points.pcd"))
    mp = M.voxel_downsample(raw, voxel)
    mn, _ = M.estimate_features(mp, k=10)
    keep = np.abs(mn[:, 2]) < 0.7
    mp, mn = mp[keep], mn[keep]
    return mp, mn, cKDTree(mp)


def read_bag(bag_path, limit):
    import rosbag
    from sensor_msgs import point_cloud2
    odoms, scans = [], []
    bag = rosbag.Bag(bag_path)
    for topic, m, _ in bag.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
        ts = m.header.stamp.to_sec()
        if topic == "/aft_mapped_to_init":
            R = M.quat_to_R(m.pose.pose.orientation)
            p = np.array([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])
            odoms.append((ts, M.T_from_rt(R, p)))
        else:
            a = np.array(list(point_cloud2.read_points(m, field_names=("x", "y", "z"),
                                                       skip_nans=True)), dtype=np.float64)
            if len(a) >= 100:
                scans.append((ts, a[:, :3]))
            if limit and len(scans) >= limit:
                break
    bag.close()
    odoms.sort(key=lambda x: x[0])
    return odoms, scans


def odom_at(odoms, ts):
    return min(odoms, key=lambda x: abs(x[0] - ts))[1] if odoms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", default="map/loc_robust_1123_222906")
    ap.add_argument("--bag", default="loc_robust.bag")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--start", type=int, default=40, help="跳过开头(定位节点加载竞态)")
    ap.add_argument("--tau", type=float, default=None, help="只跑 threshold_rma 用")
    ap.add_argument("--out", default="experiments/a6/e2e_gate_replay.json")
    args = ap.parse_args()

    # 部署门控阈值（与 yaml 一致）
    GOOD, LOST, OOM, MAXR = 0.55, 0.45, 0.55, 0.25

    print("=== 加载地图 ===")
    mp, mn, tree = load_map(args.map_dir)
    print("  地图 %d 点（地面过滤后）" % len(mp))
    print("=== 读 bag ===")
    odoms, scans = read_bag(args.bag, args.limit + args.start)
    print("  odom %d  扫描 %d" % (len(odoms), len(scans)))

    # 真值位姿：地图 lidar_poses（sensor→map）；map_localizer 跟踪的是 T_map_cinit，
    # 这里简化：用地图位姿作为 T0，跑 matcher，看 inlier（不评误差，评门控）。
    pose_lines = np.loadtxt(os.path.join(args.map_dir, "lidar_poses.txt"))
    ts_pose = pose_lines[:, 0]
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation as Rot
    tr = ts_pose - ts_pose[0]
    cs_t = [CubicSpline(tr, pose_lines[:, 1 + i]) for i in range(3)]
    rv = Rot.from_quat(pose_lines[:, 4:8]).as_rotvec()
    cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]

    def pose_at(tk):
        tk = float(np.clip(tk, 0, tr[-1]))
        T = np.eye(4)
        T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
        T[:3, 3] = [c(tk) for c in cs_t]
        return T

    rows = []
    label_cnt = {}
    for i, (ts, xyz) in enumerate(scans):
        if i < args.start:
            continue
        # /cloud_registered 与地图同在建图 cinit 系 -> 正确初值是单位阵（不是地图 body 位姿）。
        # 这是本实验踩过的坑：用 Tk(T_cinit_body) 当 T0 会整体错位、inlier 掉到 0.02。
        Tk = np.eye(4)
        oT = odom_at(odoms, ts)
        if oT is None:
            continue
        src = M.voxel_downsample(xyz, 0.25)
        sn, _ = M.estimate_features(src, k=min(10, len(src) - 1))
        fg = src[np.abs(sn[:, 2]) < 0.7] if len(src) > 10 else src
        if len(fg) < 50:
            fg = src
        # 初值：用真值位姿（理想跟踪），只看 matcher 的 inlier 分布
        try:
            T_new, inlier, rms, sc, sc0 = M.correlative_multiscale_align(
                fg, mp, mn, tree, Tk,
                corr=(1.0, 0.5), corr_yaw=(5.0, 1.25),
                fine=(0.4, 30), constrain_3dof=True,
                prefer_init=False, init_margin=0.15)
        except Exception as e:
            rows.append({"i": i, "err": str(e)})
            continue
        # 门控判定（复刻 map_localizer 1916-1935 + emit_pose）
        if inlier < OOM:
            label = "OUT_OF_MAP"
        elif inlier < LOST or rms > MAXR:
            label = "LOST"
        elif inlier >= GOOD and rms < MAXR:
            label = "TRACKING"
        else:
            label = "DEGRADED"
        label_cnt[label] = label_cnt.get(label, 0) + 1
        rows.append({"i": i, "ts": ts, "inlier": float(inlier), "rms": float(rms),
                     "label": label})
        if (i - args.start + 1) % 15 == 0:
            print("  %d 帧  inl=%.3f rms=%.3f -> %s" % (i + 1, inlier, rms, label))

    n = len(rows)
    print("\n=== 门控状态占比（图内正样本序列，n=%d）===" % n)
    for lab in ("TRACKING", "DEGRADED", "LOST", "OUT_OF_MAP"):
        c = label_cnt.get(lab, 0)
        print("  %-12s %3d  (%.1f%%)" % (lab, c, 100.0 * c / max(1, n)))
    ii = np.array([r["inlier"] for r in rows if "inlier" in r])
    if len(ii):
        print("\n  inlier: min=%.3f p5=%.3f p50=%.3f" % (ii.min(), np.percentile(ii, 5), np.percentile(ii, 50)))

    summary = {"n": n, "label_cnt": label_cnt,
               "inlier": {"min": float(ii.min()) if len(ii) else None,
                          "p5": float(np.percentile(ii, 5)) if len(ii) else None,
                          "p50": float(np.percentile(ii, 50)) if len(ii) else None},
               "thresholds": {"good": GOOD, "lost": LOST, "oom": OOM, "max_rms": MAXR},
               "rows": rows}
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n写出 %s" % args.out)


if __name__ == "__main__":
    main()
