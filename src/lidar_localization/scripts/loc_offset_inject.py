#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""偏移注入鲁棒性测试：验证 global_reloc 在「车不在建图起点」时仍能重定位。

背景（2026-12-08 实测结论）
--------------------------
旧版 hierarchical_search 的 xy 搜索窗只有 ±1 m，而 Scan Context 的 anchor 会因
场景自相似**系统性偏移**（本图 map_1119_yjh_v4 实测偏 7.79 m，top-20 候选全部偏
7~11 m）。于是车若在离建图起点较远处启动（LIO 世界系与 map 世界系差一个大平移），
粗搜永远够不着真值，精配落到伪极小 —— 表现为「+120m 平移偏移时误差 32.7 m」。

修复：级 1 把 xy 搜索窗放大到 ±10 m、yaw 细化到 7.5°，用向量化 KDTree 查询一次
拿到 inl≈0.99 的粗解。本脚本把「点云 + 位姿同步施加世界系偏移」的真实数据注入
一遍，量化修复前后的误差。

用法
----
    python3 loc_offset_inject.py --map map/map_1119_yjh_v4 --bag loc_layer.bag

判据（与离线全量评测口径一致）
------------------------------
- 每个偏移案例精配后 inlier ≥ 0.95
- 平移误差 < 2 m、航向误差 < 1°
"""
import argparse
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import map_localizer as M
import scan_context as SC
import loc_crosssession as LC


def load_first_frame(bag_path):
    import rosbag
    from sensor_msgs import point_cloud2
    bag = rosbag.Bag(bag_path)
    odoms, scans = [], []
    for _, m, _ in bag.read_messages(topics=["/aft_mapped_to_init"]):
        R = M.quat_to_R(m.pose.pose.orientation)
        t = np.array([m.pose.pose.position.x, m.pose.pose.position.y,
                      m.pose.pose.position.z])
        odoms.append((m.header.stamp.to_sec(), M.T_from_rt(R, t)))
    for _, m, _ in bag.read_messages(topics=["/cloud_registered"]):
        a = np.array(list(point_cloud2.read_points(
            m, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
        if len(a) < 100:
            continue
        scans.append((m.header.stamp.to_sec(),
                      M.voxel_downsample(a[:, :3].astype(float), 0.25)))
        if len(scans) >= 3:
            break
    bag.close()
    ts, pts0 = scans[0]
    j = min(range(len(odoms)), key=lambda i: abs(odoms[i][0] - ts))
    return ts, pts0, odoms[j][1], odoms


def make_args():
    class A(object):
        pass
    a = A()
    a.gate_dist = 0.4
    a.reloc_z = 3.0
    a.reloc_xy = 10.0          # ← 修复关键：大 xy 窗
    a.filter_ground = True
    a.ground_nz_thresh = 0.3
    a.sc_min_dist = 0.45
    a.fine_dist = [1.5, 0.8, 0.4, 0.2]
    a.fine_iters = 30
    return a


def reloc_one(pts_s, Tcb_s, map_pts, map_normals, tree, sc_db, args):
    """对一帧（已施加偏移的扫描 + 位姿）做全局重定位，返回 map 系 T。"""
    scan_sensor = M.transform_pts(M.t_inverse(Tcb_s), pts_s)
    T_mb, dist = sc_db.query(scan_sensor, topk=10, min_dist=args.sc_min_dist)
    if T_mb is None:
        return None, None, None
    anchor = T_mb[:3, 3].copy()
    pts_use = pts_s
    sn, _ = M.estimate_features(pts_s, k=min(10, len(pts_s) - 1))
    fg = pts_s[np.abs(sn[:, 2]) < args.ground_nz_thresh]
    if len(fg) >= 50:
        pts_use = fg
    T_c, inl_c = LC.hierarchical_search(
        np.eye(4), pts_use, tree, args, anchor_pos=anchor, T_cb=Tcb_s)
    T_f, inl_f, rms_f = LC.refine(T_c, pts_use, map_pts, map_normals, tree, args)
    return T_f, inl_f, rms_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--bag", required=True)
    args_c = ap.parse_args()

    print("[1/3] 先验地图 + Scan Context")
    map_pts, map_normals, tree = LC.load_prior_map(args_c.map, 0.3)
    sc_db = SC.ScanContextDB.load(
        args_c.map.rstrip("/") + "/scan_context_db.npz")

    print("[2/3] 读首帧扫描 + LIO 位姿")
    ts, pts0, T_cb0, odoms = load_first_frame(args_c.bag)

    # 基准：无偏移下求 T_ref（作为真值参考）
    args = make_args()
    T_ref, inl_ref, _ = reloc_one(pts0, T_cb0, map_pts, map_normals,
                                  tree, sc_db, args)
    if T_ref is None:
        raise SystemExit("基准帧重定位失败，无法继续")
    print("  基准 T t=%s yaw=%.2f° inl=%.3f\n"
          % (np.round(T_ref[:3, 3], 2), math.degrees(M.yaw_of(T_ref)), inl_ref))

    cases = [
        ("无偏移", np.eye(4)),
        ("平移 +30/0", M.T_from_rt(np.eye(3), [30, 0, 0])),
        ("平移 -80/0", M.T_from_rt(np.eye(3), [-80, 0, 0])),
        ("平移 +120/-80", M.T_from_rt(np.eye(3), [120, -80, 0])),
        ("旋转 +90°", M.T_from_rt(M.rot_z(90), [0, 0, 0])),
        ("旋转 +160°", M.T_from_rt(M.rot_z(160), [0, 0, 0])),
        ("旋转 -135°", M.T_from_rt(M.rot_z(-135), [0, 0, 0])),
        ("旋转 180°", M.T_from_rt(M.rot_z(180), [0, 0, 0])),
        ("旋转 90°+平移 40", M.compose(
            M.T_from_rt(M.rot_z(90), [0, 0, 0]), M.T_from_rt(np.eye(3), [40, 0, 0]))),
    ]

    print("[3/3] 偏移注入（点云 + 位姿同步施加世界系偏移）\n")
    print("%-16s %8s %8s %8s %8s %s"
          % ("案例", "err_t(m)", "err_yaw", "inl", "rms", "判定"))
    print("-" * 62)
    n_ok = 0
    for tag, off in cases:
        t0 = time.time()
        off_inv = M.t_inverse(off)
        pts_s = M.transform_pts(off, pts0)
        Tcb_s = M.compose(off, T_cb0)
        T_expect = M.compose(T_ref, off_inv)   # 施加偏移后应有的解
        T_f, inl_f, rms_f = reloc_one(pts_s, Tcb_s, map_pts, map_normals,
                                      tree, sc_db, args)
        if T_f is None:
            print("%-16s %8s %8s %8s %8s 失败(SC未命中)" % (tag, "-", "-", "-", "-"))
            continue
        et = np.linalg.norm(T_f[:3, 3] - T_expect[:3, 3])
        ey = abs(math.degrees(M.yaw_of(T_f) - M.yaw_of(T_expect)))
        ok = (inl_f >= 0.95) and (et < 2.0) and (ey < 1.0)
        n_ok += 1 if ok else 0
        print("%-16s %8.2f %7.2f° %8.3f %8.3f  %s  (%.0fs)"
              % (tag, et, ey, inl_f, rms_f, "✓" if ok else "✗", time.time() - t0))
        sys.stdout.flush()

    print("-" * 62)
    print("通过 %d/%d" % (n_ok, len(cases)))
    return 0 if n_ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
