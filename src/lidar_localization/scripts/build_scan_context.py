#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从地图的关键帧 PCD + lidar_poses.txt 建 Scan Context 描述子库（离线）。

用法：
  python3 build_scan_context.py --map-dir map/map_1116_yjh4
  # 生成 map/map_1116_yjh4/scan_context_db.npz

定位节点用 --scan_context_db 指向这个 .npz，即可在首帧/LOST 时全局重定位。
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_localizer as M
import scan_context as SC


def quat_to_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def parse_poses(path):
    poses = []
    for line in open(path, "r"):
        v = line.split()
        if len(v) < 8:
            continue
        ts = float(v[0])
        x, y, z = float(v[1]), float(v[2]), float(v[3])
        qx, qy, qz, qw = float(v[4]), float(v[5]), float(v[6]), float(v[7])
        R = quat_to_R(qx, qy, qz, qw)
        T = M.T_from_rt(R, [x, y, z])
        yaw = SC.yaw_from_R(R)
        poses.append((ts, T, yaw))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", required=True, help="地图目录（含关键帧 PCD + lidar_poses.txt）")
    ap.add_argument("--out", default="", help="输出 .npz（默认 map-dir/scan_context_db.npz）")
    ap.add_argument("--max-range", type=float, default=80.0)
    ap.add_argument("--nr", type=int, default=20)
    ap.add_argument("--ns", type=int, default=60)
    args, _ = ap.parse_known_args()

    map_dir = args.map_dir.rstrip("/")
    out = args.out or os.path.join(map_dir, "scan_context_db.npz")
    pose_path = os.path.join(map_dir, "lidar_poses.txt")
    if not os.path.exists(pose_path):
        print("[ERR] 找不到 %s" % pose_path)
        return 1
    poses = parse_poses(pose_path)

    pcd_files = sorted(glob.glob(os.path.join(map_dir, "*.pcd")))
    pcd_files = [f for f in pcd_files if "all_" not in os.path.basename(f)]

    descs, rks, Ts, yaws = [], [], [], []
    if pcd_files:
        # 有关键帧 PCD：直接用
        print("位姿 %d 行，关键帧 PCD %d 个" % (len(poses), len(pcd_files)))
        for f in pcd_files:
            ts = float(os.path.basename(f)[:-4])
            best = min(poses, key=lambda p: abs(p[0] - ts))
            pts = M.read_pcd_xyz(f)
            pts_s = M.transform_pts(M.t_inverse(best[1]), pts)   # 世界系 -> 传感器系
            desc = SC.compute_descriptor(pts_s, Nr=args.nr, Ns=args.ns, max_range=args.max_range)
            descs.append(desc)
            rks.append(SC.ring_key(desc))
            Ts.append(best[1])
            yaws.append(best[2])
    else:
        # 无关键帧：从累积地图 + 轨迹提取"虚拟扫描"（室外开阔，球近似线视，够用）
        map_path = os.path.join(map_dir, "all_downsampled_points.pcd")
        if not os.path.exists(map_path):
            print("[ERR] 没有关键帧 PCD，也没有 all_downsampled_points.pcd")
            return 1
        from scipy.spatial import cKDTree
        map_pts = M.voxel_downsample(M.read_pcd_xyz(map_path), 0.25)
        tree = cKDTree(map_pts)
        step = max(1, len(poses) // 200)   # 目标约 200 帧
        sel = list(range(0, len(poses), step))
        print("位姿 %d 行，无关键帧 → 从累积地图取 %d 帧虚拟扫描（建库）" % (len(poses), len(sel)))
        for i in sel:
            ts, T, yaw = poses[i]
            idx = tree.query_ball_point(T[:3, 3], args.max_range)
            if len(idx) < 200:
                continue
            pts = map_pts[idx]
            if len(pts) > 8000:
                pts = pts[np.random.default_rng(0).choice(len(pts), 8000, replace=False)]
            pts_s = M.transform_pts(M.t_inverse(T), pts)
            desc = SC.compute_descriptor(pts_s, Nr=args.nr, Ns=args.ns, max_range=args.max_range)
            descs.append(desc)
            rks.append(SC.ring_key(desc))
            Ts.append(T)
            yaws.append(yaw)

    descs = np.array(descs, dtype=np.float32)
    rks = np.array(rks, dtype=np.float32)
    Ts = np.array(Ts, dtype=np.float64)
    yaws = np.array(yaws, dtype=np.float64)
    np.savez(out, descriptors=descs, ring_keys=rks, poses=Ts, yaws=yaws)
    print("已保存 %d 个描述子 -> %s" % (len(descs), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
