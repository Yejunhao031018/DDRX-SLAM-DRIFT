#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线评测 bag 回放：原 loc_layer bag（含原定位层 T 和 LIO）vs 新定位层输出。

用法：
  python3 scripts/eval_bag.py \
    --bag loc_robust.bag \
    --prior-map-dir map/loc_robust_1123_222906 \
    --out-bag /tmp/bagtest/out.bag \
    --mode time \
    --out-csv /tmp/bagtest/eval.csv

  --mode time    : 同会话，按时间找 GT（地图 lidar_poses）
  --mode spatial : 跨会话，按最近空间位置找 GT（v4 等另一场地图）

输出：
  * 原定位层（bag 里的 map->camera_init T）的 ATE 作为 baseline
  * 新定位层（out bag 里的 /localization/pose）的 ATE
  * T 跳变、z/姿态、LOST、有效段
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import rosbag
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "lidar_localization", "scripts"))
import build_scan_context as B


def T_of(p, q):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def rpy_of(R):
    return Rotation.from_matrix(R).as_euler("xyz", degrees=True)


def read_bag(bag_path):
    odom = []      # (t, T)
    t_map = {}     # t -> T_map_camera_init (原定位层)
    poses = []     # (t, x,y,z,roll,pitch,yaw) 新定位层
    status = []    # (t, dict)
    inits = []
    with rosbag.Bag(bag_path) as bag:
        for topic, msg, t in bag.read_messages(
                topics=["/aft_mapped_to_init", "/tf", "/localization/pose",
                        "/localization/status", "/initialpose"]):
            ts = t.to_sec()
            if topic == "/aft_mapped_to_init":
                odom.append((ts, T_of(msg.pose.pose.position, msg.pose.pose.orientation)))
            elif topic == "/initialpose":
                p = msg.pose.pose.position
                inits.append((ts, p.x, p.y, p.z))
            elif topic == "/localization/pose":
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                rpy = rpy_of(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix())
                poses.append((ts, p.x, p.y, p.z, rpy[0], rpy[1], rpy[2]))
            elif topic == "/localization/status":
                try:
                    status.append((ts, json.loads(msg.data)))
                except Exception:
                    pass
            else:
                for tr in msg.transforms:
                    if tr.header.frame_id == "map" and tr.child_frame_id == "camera_init":
                        t_map[ts] = T_of(tr.transform.translation, tr.transform.rotation)
    return odom, t_map, poses, status, inits


def nearest(d, ts):
    if not d:
        return None
    k = min(d, key=lambda x: abs(x - ts))
    return d[k]


def gt_pose(gt, t, x, y, mode, gt_xy):
    # gt: list of (t, T); return (gx,gy,gz,gyaw)
    if not gt:
        return None
    if mode == "time":
        item = min(gt, key=lambda p: abs(p[0] - t))
    else:
        item = min(gt, key=lambda p: (p[1][0, 3] - x) ** 2 + (p[1][1, 3] - y) ** 2)
    T = item[1]
    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    return T[0, 3], T[1, 3], T[2, 3], yaw


def stats(errs):
    e = np.asarray(errs, float)
    if not len(e):
        return None
    return dict(n=len(e), mean=float(e.mean()), median=float(np.median(e)),
                rmse=float(np.sqrt(np.mean(e * e))), p95=float(np.percentile(e, 95)),
                max=float(e.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--prior-map-dir", required=True)
    ap.add_argument("--out-bag", required=True)
    ap.add_argument("--mode", choices=("time", "spatial"), default="time")
    ap.add_argument("--good-z", type=float, default=5.0,
                    help="LIO z 超过此值视为已发散，不计入精度统计")
    ap.add_argument("--good-rpy", type=float, default=25.0,
                    help="LIO roll/pitch 超过此值视为已发散")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--summary", default="")
    args = ap.parse_args()

    odom, t_orig, poses_new, status, inits = read_bag(args.bag)
    odom_new, t_new, poses_out, status_new, _ = read_bag(args.out_bag)
    if not odom:
        print("[eval] 原 bag 没有 /aft_mapped_to_init")
        return 1
    if not t_new:
        print("[eval] 新 bag 没有 map->camera_init TF")
        return 1

    gt = B.parse_poses(os.path.join(args.prior_map_dir, "lidar_poses.txt"))
    t0 = odom[0][0]

    # 逐帧：原定位层输出 = T_orig @ odom；新输出 = /localization/pose（没有 pose 时用 T_new @ odom）
    rows = []
    e_base, e_new, z_base, z_new, yaw_base, yaw_new = [], [], [], [], [], []
    good_flags = []
    t_orig_jumps, t_new_jumps = [], []
    t_orig_xy_jumps, t_new_xy_jumps = [], []
    prev_base = prev_new = None
    pose_by_t = {p[0]: p for p in poses_new}
    for ts, T_cb in odom:
        To = nearest(t_orig, ts)
        Tn = nearest(t_new, ts)
        if To is None or Tn is None:
            continue
        Bp = To @ T_cb
        if ts in pose_by_t:
            p = pose_by_t[ts]
            Np = np.array([p[1], p[2], p[3]])
            yaw_n = p[6]
        else:
            Np = (Tn @ T_cb)[:3, 3]
            yaw_n = math.degrees(math.atan2((Tn @ T_cb)[1, 0], (Tn @ T_cb)[0, 0]))
        g = gt_pose(gt, ts, Np[0], Np[1], args.mode, None)
        if g is None:
            continue
        gx, gy, gz, gyaw = g
        # LIO 是否还健康
        rpy = rpy_of(T_cb[:3, :3])
        good = (abs(T_cb[2, 3]) <= args.good_z and
                max(abs(rpy[0]), abs(rpy[1])) <= args.good_rpy)
        good_flags.append(good)
        eb = math.hypot(Bp[0, 3] - gx, Bp[1, 3] - gy)
        en = math.hypot(Np[0] - gx, Np[1] - gy)
        e_base.append(eb); e_new.append(en)
        z_base.append(abs(Bp[2, 3] - gz)); z_new.append(abs(Np[2] - gz))
        yaw_b = math.degrees(math.atan2(Bp[1, 0], Bp[0, 0]))
        yaw_base.append(abs((yaw_b - gyaw + 180) % 360 - 180))
        yaw_new.append(abs((yaw_n - gyaw + 180) % 360 - 180))
        if prev_base is not None:
            t_orig_jumps.append(float(np.linalg.norm(To[:3, 3] - prev_base[:3, 3])))
            t_new_jumps.append(float(np.linalg.norm(Tn[:3, 3] - prev_new[:3, 3])))
            t_orig_xy_jumps.append(float(np.linalg.norm(To[:2, 3] - prev_base[:2, 3])))
            t_new_xy_jumps.append(float(np.linalg.norm(Tn[:2, 3] - prev_new[:2, 3])))
        prev_base, prev_new = To, Tn
        rows.append((ts - t0, Bp[0, 3], Bp[1, 3], Bp[2, 3], yaw_b,
                     Np[0], Np[1], Np[2], yaw_n, gx, gy, gz, gyaw, eb, en, int(good)))

    good_idx = [i for i, f in enumerate(good_flags) if f]
    def sub(a):
        return [a[i] for i in good_idx]
    sb, sn = stats(sub(e_base)), stats(sub(e_new))
    zb, zn = stats(sub(z_base)), stats(sub(z_new))
    yb, yn = stats(sub(yaw_base)), stats(sub(yaw_new))
    lost = [s for _, s in status_new if s.get("state") == "LOST"]
    tr = [s for _, s in status_new if s.get("state") == "TRACKING"]
    inl = [s.get("inlier", 0) for _, s in status_new]
    zs = [s.get("z", 0) for _, s in status_new]

    lines = []
    lines.append("=== bag 回放评测 ===")
    lines.append("bag: %s" % args.bag)
    lines.append("prior: %s (mode=%s)" % (args.prior_map_dir, args.mode))
    lines.append("frames: odom=%d, origT=%d, newT=%d, newPose=%d, status=%d"
                 % (len(odom), len(t_orig), len(t_new), len(poses_new), len(status_new)))
    lines.append("good segment: %d/%d (LIO |z|<=%.1f, |roll/pitch|<=%.0f)"
                 % (len(good_idx), len(good_flags), args.good_z, args.good_rpy))
    lines.append("initialpose (原bag): %d 次" % len(inits))
    if sb:
        lines.append("--- 有效段：位置误差 (m) ---")
        lines.append("baseline(原T): mean %.2f median %.2f rmse %.2f p95 %.2f max %.2f"
                     % (sb["mean"], sb["median"], sb["rmse"], sb["p95"], sb["max"]))
        lines.append("new     (新T): mean %.2f median %.2f rmse %.2f p95 %.2f max %.2f"
                     % (sn["mean"], sn["median"], sn["rmse"], sn["p95"], sn["max"]))
        lines.append("--- 有效段：z / yaw ---")
        lines.append("z   baseline mean %.2f max %.2f | new mean %.2f max %.2f"
                     % (zb["mean"], zb["max"], zn["mean"], zn["max"]))
        lines.append("yaw baseline mean %.2f max %.2f | new mean %.2f max %.2f (deg)"
                     % (yb["mean"], yb["max"], yn["mean"], yn["max"]))
    if t_orig_jumps:
        lines.append("--- T 跳变 (m) ---")
        lines.append("baseline max %.2f p95 %.2f | new max %.2f p95 %.2f (含 z)"
                     % (max(t_orig_jumps), np.percentile(t_orig_jumps, 95),
                        max(t_new_jumps), np.percentile(t_new_jumps, 95)))
        lines.append("x/y only: baseline max %.2f p95 %.2f | new max %.2f p95 %.2f"
                     % (max(t_orig_xy_jumps), np.percentile(t_orig_xy_jumps, 95),
                        max(t_new_xy_jumps), np.percentile(t_new_xy_jumps, 95)))
    if status_new:
        lines.append("--- 新定位层状态 ---")
        lines.append("LOST %d, TRACKING %d, inlier mean %.2f, z mean %.2f"
                     % (len(lost), len(tr),
                        float(np.mean(inl)) if inl else 0,
                        float(np.mean(zs)) if zs else 0))
    txt = "\n".join(lines)
    print(txt)
    if args.summary:
        open(args.summary, "w").write(txt + "\n")
    if args.out_csv:
        with open(args.out_csv, "w") as f:
            f.write("t,base_x,base_y,base_z,base_yaw,new_x,new_y,new_z,new_yaw,"
                    "gt_x,gt_y,gt_z,gt_yaw,err_base,err_new,good\n")
            for r in rows:
                f.write("%.6f,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,%.3f,"
                        "%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%d\n" % r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
