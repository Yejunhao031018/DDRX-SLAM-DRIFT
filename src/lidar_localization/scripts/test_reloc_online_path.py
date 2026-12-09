#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在线重定位路径回归：验证 map_localizer.try_scan_context 的新实现。

与 loc_offset_inject.py 的区别
------------------------------
那个脚本调的是离线评测工具 loc_crosssession.hierarchical_search；
本脚本调的是**在线节点 map_localizer.py 内的同名实现**
（hierarchical_reloc + multiscale_refine），即 ROS 节点真正会跑的代码路径。
这样能证明「离线验证过的算法」确实被搬进了在线节点，而不是各写一套。

判据与部署清单一致
------------------
inlier >= 0.95、平移误差 < 2 m、航向误差 < 1°

用法
----
    python3 test_reloc_online_path.py --map map/map_1119_yjh_v4 --bag loc_layer.bag
"""
import argparse
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import map_localizer as M          # noqa: E402
import scan_context as SC          # noqa: E402


def load_prior_map(map_dir, voxel=0.3, k=10):
    import os
    from scipy.spatial import cKDTree
    cache = "/tmp/loc_prior_%s_v%.2f.npz" % (os.path.basename(os.path.normpath(map_dir)), voxel)
    if os.path.exists(cache):
        z = np.load(cache)
        return z["pts"], z["normals"], cKDTree(z["pts"])
    pts = M.voxel_downsample(M.read_pcd_xyz(os.path.join(map_dir, "all_downsampled_points.pcd")), voxel)
    normals, _ = M.estimate_features(pts, k=k)
    np.savez_compressed(cache, pts=pts, normals=normals)
    return pts, normals, cKDTree(pts)


def load_first_frame(bag_path):
    import rosbag
    from sensor_msgs import point_cloud2
    bag = rosbag.Bag(bag_path)
    odoms, scans = [], []
    for _, m, _ in bag.read_messages(topics=["/aft_mapped_to_init"]):
        R = M.quat_to_R(m.pose.pose.orientation)
        t = np.array([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])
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
    return pts0, odoms[j][1]


def reloc_online_path(pts_s, Tcb_s, map_pts, map_normals, tree, sc_db, P, echo=False):
    """完全复刻在线节点 try_scan_context 的调用序列（见 map_localizer.py）。

    新路径（sc_min_dist 0.60 + 多地点候选 + 精配门控）：
      SC 只做锚点召回 → 按平面地点聚类得到 1~3 个候选 → 每个都层级重定位+精配
      → 取精配 inlier 最大者 → 低于 out_of_map_inlier 则拒绝。
    """
    scan_sensor = M.transform_pts(M.t_inverse(Tcb_s), pts_s)
    cands = sc_db.query_candidates(
        scan_sensor, topk=P.get("sc_topk", 20), min_dist=P["sc_min_dist"],
        merge_dist=P.get("sc_merge_dist", 5.0),
        max_places=P.get("sc_max_places", 3))
    if not cands:
        return None, None, None
    pts_use = pts_s
    sn, _ = M.estimate_features(pts_s, k=min(10, len(pts_s) - 1))
    fg = pts_s[np.abs(sn[:, 2]) < P["ground_nz_thresh"]]
    if len(fg) >= 50:
        pts_use = fg
    best = None
    for T_cand, _d in cands:
        anchor = T_cand[:3, 3].copy()
        T_c, inl_c = M.hierarchical_reloc(
            pts_use, tree, anchor_pos=anchor, t_cb=Tcb_s[:3, 3],
            xy_r=P["reloc_xy"], xy_step=P["reloc_xy_step"],
            z_r=P["reloc_z"], z_step=P["reloc_z_step"],
            yaw_step=P["reloc_yaw_step"], n_coarse=P["reloc_n_coarse"],
            xy_step3=P["reloc_xy_step3"], z_step3=P["reloc_z_step3"],
            yaw_step3=P["reloc_yaw_step3"], n_coarse3=P["reloc_n_coarse3"],
            gate1=0.5, gate2=0.4, workers=P["reloc_workers"],
            log=(lambda s: print("      " + s)) if echo else None)
        T_f, inl_f, rms_f = M.multiscale_refine(
            T_c, pts_use, map_pts, map_normals, tree,
            fine_dist=(1.5, 0.8, 0.4, 0.2), gate=0.4, iters=30)
        if np.isfinite(inl_f) and (best is None or inl_f > best[1]):
            best = (T_f, inl_f, rms_f)
    if best is None:
        return None, None, None
    if best[1] < P.get("out_of_map_inlier", 0.55):
        return None, best[1], best[2]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--n-coarse", type=int, default=100)
    ap.add_argument("--workers", type=int, default=-1,
                    help="KDTree 并行线程数；0=串行（模拟车机 scipy 0.19）")
    ap.add_argument("--echo", action="store_true")
    a = ap.parse_args()

    P = dict(sc_min_dist=0.60, sc_merge_dist=5.0, sc_max_places=3, sc_topk=20,
             out_of_map_inlier=0.55, ground_nz_thresh=0.7,
             reloc_xy=10.0, reloc_xy_step=2.5, reloc_z=2.0, reloc_z_step=1.0,
             reloc_yaw_step=7.5, reloc_n_coarse=a.n_coarse,
             reloc_xy_step3=0.2, reloc_z_step3=0.1, reloc_yaw_step3=0.5,
             reloc_n_coarse3=300, reloc_workers=a.workers)

    print("[1/3] 先验地图 + Scan Context")
    map_pts, map_normals, tree = load_prior_map(a.map)
    sc_db = SC.ScanContextDB.load(a.map.rstrip("/") + "/scan_context_db.npz")
    print("  %d 点 / %d 描述子" % (len(map_pts), len(sc_db.poses)))

    print("[2/3] 读首帧")
    pts0, T_cb0 = load_first_frame(a.bag)
    print("  %d 点" % len(pts0))

    print("[3/3] 基准 + 9 个偏移案例（在线路径）")
    T_ref, inl_ref, _ = reloc_online_path(pts0, T_cb0, map_pts, map_normals, tree, sc_db, P)
    if T_ref is None:
        raise SystemExit("基准帧重定位失败")
    print("  基准 T t=%s yaw=%.2f° inl=%.3f\n" % (np.round(T_ref[:3, 3], 2),
                                                   math.degrees(M.yaw_of(T_ref)), inl_ref))

    cases = [
        ("无偏移", np.eye(4)),
        ("平移 +30/0", M.T_from_rt(np.eye(3), [30, 0, 0])),
        ("平移 -80/0", M.T_from_rt(np.eye(3), [-80, 0, 0])),
        ("平移 +120/-80", M.T_from_rt(np.eye(3), [120, -80, 0])),
        ("旋转 +90°", M.T_from_rt(M.rot_z(90), [0, 0, 0])),
        ("旋转 +160°", M.T_from_rt(M.rot_z(160), [0, 0, 0])),
        ("旋转 -135°", M.T_from_rt(M.rot_z(-135), [0, 0, 0])),
        ("旋转 180°", M.T_from_rt(M.rot_z(180), [0, 0, 0])),
        ("旋转 90°+平移 40", M.compose(M.T_from_rt(M.rot_z(90), [0, 0, 0]),
                                       M.T_from_rt(np.eye(3), [40, 0, 0]))),
    ]

    print("%-16s %8s %9s %8s %8s %8s %s"
          % ("案例", "err_t(m)", "err_xy(m)", "err_yaw", "inl", "rms", "判定"))
    print("-" * 78)
    n_ok = 0
    for tag, off in cases:
        t0 = time.time()
        off_inv = M.t_inverse(off)
        T_f, inl_f, rms_f = reloc_online_path(M.transform_pts(off, pts0),
                                              M.compose(off, T_cb0),
                                              map_pts, map_normals, tree, sc_db,
                                              P, echo=a.echo)
        if T_f is None:
            print("%-16s %8s  SC 未命中" % (tag, "-"))
            continue
        T_exp = M.compose(T_ref, off_inv)
        et = float(np.linalg.norm(T_f[:3, 3] - T_exp[:3, 3]))
        exy = float(np.linalg.norm(T_f[:2, 3] - T_exp[:2, 3]))
        ey = abs(math.degrees(M.yaw_of(T_f) - M.yaw_of(T_exp)))
        ok = (inl_f >= 0.95) and (et < 2.0) and (ey < 1.0)
        n_ok += 1 if ok else 0
        print("%-16s %8.2f %9.2f %8.2f %8.3f %8.3f  %s  (%.0fs)"
              % (tag, et, exy, ey, inl_f, rms_f, "✓" if ok else "✗", time.time() - t0))
        sys.stdout.flush()

    print("-" * 78)
    print("通过 %d/%d" % (n_ok, len(cases)))
    return 0 if n_ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())