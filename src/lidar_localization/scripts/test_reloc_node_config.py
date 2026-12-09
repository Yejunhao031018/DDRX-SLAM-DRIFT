#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按**在线节点真实配置**验证层级重定位（voxel 0.25 + filter_ground nz<0.7）。

为什么另写一个
--------------
test_reloc_online_path.py 用 voxel 0.3、未滤地图、扫描按 0.3 滤——
那是离线评测口径，**不是** map_localizer 节点的实际点集。
本脚本严格镜像 main() 里的加载顺序：
  read_pcd -> voxel_downsample(voxel=0.25) -> cKDTree -> estimate_features(k=10)
  -> 若 filter_ground: keep=|nz|<0.7 过滤 map_pts/normals 并 **重建 tree**
扫描端同理：voxel 0.25 -> estimate_features(k=10) -> keep=|nz|<0.7
然后跑 try_scan_context 的同一调用序列（hierarchical_reloc + multiscale_refine）。
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_localizer as M          # noqa: E402
import scan_context as SC          # noqa: E402


def node_load_map(map_path, voxel=0.25, norm_k=10, filter_ground=True, ground_nz_thresh=0.7):
    """完全复刻 main() 1329~1393 的地图加载。"""
    raw = M.read_pcd_xyz(map_path)
    map_pts = M.voxel_downsample(raw, voxel)
    from scipy.spatial import cKDTree
    tree = cKDTree(map_pts)
    map_normals, map_curv = M.estimate_features(map_pts, k=norm_k)
    n_raw_map = len(map_pts)
    if filter_ground:
        keep = np.abs(map_normals[:, 2]) < ground_nz_thresh
        map_pts = map_pts[keep]
        map_normals = map_normals[keep]
        map_curv = map_curv[keep]
        tree = cKDTree(map_pts)
    print("  地图 %d -> voxel %.2f %d 点 -> 地面过滤后 %d 点"
          % (len(raw), voxel, n_raw_map, len(map_pts)))
    return map_pts, map_normals, tree


def load_first_frame(bag_path, scan_voxel=0.25):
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
        scans.append((m.header.stamp.to_sec(), M.voxel_downsample(a[:, :3].astype(float), scan_voxel)))
        if len(scans) >= 3:
            break
    bag.close()
    ts, pts0 = scans[0]
    j = min(range(len(odoms)), key=lambda i: abs(odoms[i][0] - ts))
    return pts0, odoms[j][1]


def reloc_node_path(pts_s, Tcb_s, map_pts, map_normals, tree, sc_db, P, echo=False):
    """复刻 try_scan_context：SC 锚点候选 -> 地面过滤扫描 -> 逐候选 hierarchical_reloc
    -> multiscale_refine -> 取精配 inlier 最大者 -> 低于 out_of_map_inlier 拒绝。"""
    scan_sensor = M.transform_pts(M.t_inverse(Tcb_s), pts_s)
    cands = sc_db.query_candidates(
        scan_sensor, topk=P.get("sc_topk", 20), min_dist=P["sc_min_dist"],
        merge_dist=P.get("sc_merge_dist", 5.0),
        max_places=P.get("sc_max_places", 3))
    if not cands:
        return None, None, None
    pts_use = pts_s
    if P["filter_ground"] and len(pts_s) > 50:
        sn, _ = M.estimate_features(pts_s, k=min(P["norm_k"], len(pts_s) - 1))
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
    ap.add_argument("--map", required=True, help="all_downsampled_points.pcd 路径")
    ap.add_argument("--bag", required=True)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--echo", action="store_true")
    a = ap.parse_args()

    P = dict(sc_min_dist=0.60, sc_merge_dist=5.0, sc_max_places=3, sc_topk=20,
             out_of_map_inlier=0.55,
             ground_nz_thresh=0.7, norm_k=10, filter_ground=True,
             reloc_xy=10.0, reloc_xy_step=2.5, reloc_z=2.0, reloc_z_step=1.0,
             reloc_yaw_step=7.5, reloc_n_coarse=100,
             reloc_xy_step3=0.2, reloc_z_step3=0.1, reloc_yaw_step3=0.5,
             reloc_n_coarse3=300, reloc_workers=a.workers)

    print("[1/3] 按节点配置加载地图（voxel 0.25 + filter_ground nz<0.7）")
    t0 = time.time()
    map_pts, map_normals, tree = node_load_map(a.map)
    print("  加载耗时 %.1fs" % (time.time() - t0))
    sc_db = SC.ScanContextDB.load(a.map.rsplit("/", 1)[0] + "/scan_context_db.npz")
    print("  %d 描述子" % len(sc_db.poses))

    print("[2/3] 读首帧（voxel 0.25）")
    pts0, T_cb0 = load_first_frame(a.bag)
    print("  %d 点" % len(pts0))

    print("[3/3] 基准 + 9 个偏移案例（节点真实口径）")
    T_ref, inl_ref, _ = reloc_node_path(pts0, T_cb0, map_pts, map_normals, tree, sc_db, P)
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
    print("-" * 80)
    n_ok = 0
    for tag, off in cases:
        t0 = time.time()
        off_inv = M.t_inverse(off)
        T_f, inl_f, rms_f = reloc_node_path(M.transform_pts(off, pts0),
                                            M.compose(off, T_cb0),
                                            map_pts, map_normals, tree, sc_db,
                                            P, echo=a.echo)
        if T_f is None:
            print("%-16s  SC 未命中" % tag)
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
    print("-" * 80)
    print("通过 %d/%d" % (n_ok, len(cases)))
    return 0 if n_ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
