#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨会话先验地图定位离线评测（6-DOF 版）。

场景：用【A 会话】建的先验地图，定位【B 会话】的真实扫描（B != A）。
这不是自检——扫描来自另一次采集，地图里没有这些点。

与 map_localizer.py 的关系：
  * 复用同一套几何原语（read_pcd_xyz / voxel_downsample / estimate_features /
    point_to_plane / transform_pts / compose / t_inverse / rot_z / T_from_rt /
    yaw_of）和 Scan Context 库（scan_context.py），不重写算法。
  * 但**不用** map_localizer 的 3-DOF 约束。原因：3-DOF 假设"两坐标系都重力
    对齐、z 是常量"。本仓库的先验地图都是 LIO 建的，z 本身带漂移（实测
    map_1119_yjh_v4 地面沿 y 方向 −4.13 m/100 m），3-DOF 会系统性失配
    （实测同帧 3-DOF inlier 0.22 vs 6-DOF 0.53）。
  * 因此这里做 6-DOF 配准，评测时把 z 单独列出（z 漂移是地图缺陷，不是
    定位算法缺陷，不可作为定位成败的判据）。

核心评价指标（不依赖真值，也不循环论证）：
  1. **T 稳定性**：T_map_camera_init 理论上应是常量。定位成功 ⇔ T 不漂。
     x/y/yaw 的离散度是硬指标；z 单独报告（地图 z 漂移不可观测）。
  2. **inlier / rms**：扫描是否真的对上了地图。
  3. **收敛时间**：从错误初值到 T 稳定的帧数。
  4. **配准失效段**：inlier 掉到阈值以下的连续区间。

用法：
  python3 loc_crosssession.py --map map/map_1119_yjh_v4 --bag loc_layer.bag \
      --out-report /tmp/loc_cs.txt --out-tum /tmp/loc_cs.tum
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import map_localizer as M                      # noqa: E402
import scan_context as SC                      # noqa: E402

from scipy.spatial import cKDTree               # noqa: E402


# ------------------------------------------------------------------ 基础工具
def R_to_quat(R):
    """旋转矩阵 -> 四元数 (x, y, z, w)。不依赖 ROS 消息类型。"""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = (0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = ((R[2, 1] - R[1, 2]) / s, 0.25 * s,
                      (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                      0.25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                      (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    return x, y, z, w


def _inlier(T, pts, tree, dist):
    d, _ = tree.query(M.transform_pts(T, pts))
    return float((d < dist).mean())


def _subsample(pts, n):
    """等间隔抽样到 n 点，用于粗搜（控制搜索成本，保持空间分布均匀）。"""
    if len(pts) <= n:
        return pts
    return pts[::max(1, len(pts) // n)][:n]


def grid_search(T0, pts, tree, gate_dist, dz_list, dyaw_list, dxy_list):
    """在 T0 附近做 (dx, dy, dz, dyaw) 网格粗搜，返回 (best_T, best_inlier)。

    候选绕【T0 自身平移】旋转，平移是世界系下的直接偏移：

        t_cand = t0 + (dx, dy, dz),  R_cand = Rz(dyaw)·R0

    不是 `compose(ΔT, T0)`（= 绕世界原点旋转）。后者在 |t0| 大时杠杆
    |(I-Rz)t0| = 2|t0|sin(dyaw/2) 会吃掉整个搜索窗——本仓库 |t0| 中位
    24.5 m，8° 即 3.4 m。详见 map_localizer._corr_search 与
    docs/研究笔记_时延盆地.md §15.4。
    """
    best_T, best_inl = T0, _inlier(T0, pts, tree, gate_dist)
    R0 = T0[:3, :3]
    t0 = T0[:3, 3]
    for dz in dz_list:
        for dyaw in dyaw_list:
            R_cand = M.rot_z(dyaw) @ R0
            for dx in dxy_list:
                for dy in dxy_list:
                    T = M.T_from_rt(R_cand, t0 + np.array([dx, dy, dz]))
                    inl = _inlier(T, pts, tree, gate_dist)
                    if inl > best_inl:
                        best_T, best_inl = T, inl
    return best_T, best_inl


def _kdtree_query(tree, pts, workers=-1, gate=None):
    """cKDTree.query 的跨版本并行封装。

    scipy >= 1.6 用 workers=-1，1.2~1.5 用 n_jobs=-1，更早（车机 0.19.1）只能串行。
    返回 (distances, indices)。并行在小机上可把大窗粗搜从 ~50s 压到 ~4s，
    且结果与串行完全一致（仅并行执行，不改距离计算）。

    **上界剪枝（实测 2026-12-08）**：级 1 的候选点大量落在离地图很远的位置，
    普通 query 无法提前剪枝（远点比近点慢一个数量级）。加 distance_upper_bound=gate
    后远点直接返回 inf，因为最终判定本来就是 d < gate，**结果完全不变**。
    """
    kw = {} if gate is None else {"distance_upper_bound": gate}
    if workers:
        for name in ("workers", "n_jobs"):
            try:
                return tree.query(pts, k=1, **dict(kw, **{name: workers}))
            except TypeError:
                continue
    return tree.query(pts, k=1, **kw)


def _vec_inlier(P, offs, tree, gate, workers=-1):
    """向量化：P (N,3) 基准点，offs (K,3) 平移候选，返回 (K,) 各候选的 inlier。

    一次性把 K×N 个点送进 KDTree，比逐候选循环快 1~2 个数量级；再叠加并行查询
    和距离上界剪枝后，大窗粗搜从 ~47s 降到秒级。
    """
    K, N = len(offs), len(P)
    pts = (P[None, :, :] + offs[:, None, :]).reshape(-1, 3)
    d, _ = _kdtree_query(tree, pts, workers, gate)
    return (d < gate).reshape(K, N).mean(1)


def hierarchical_search(T0, pts, tree, args, anchor_pos=None, T_cb=None):
    """粗到细搜索 (yaw, z, xy)，返回 (T_best, inlier)。

    关键设计（实测得出，别改）：**先定航向，再定平移**。
    Scan Context 给的是"我在哪一段"，位置可靠、但**航向不可靠**（列移位量化
    + 自相似，实测偏 28°）。若把 SC 的位姿当 T0 直接扰动 (dx,dy,dyaw)，航向误差
    会与平移耦合——绕错误中心转 30° 会把 100 m 外的点甩到 50 m 外，网格怎么搜
    都够不着（实测只能到 0.29）。

    正确做法：给定 map 系锚点位置 p（SC 给的机体系位置），对每个候选航向 yaw，
    平移由 t = p − R(yaw)·t_cb 直接解出（保证机体系正好落在 p）。

    **实测教训（2026-12-08）**：SC 的 anchor 会因场景自相似系统性偏移（本图实测
    偏 7.79 m，且 top-20 候选全部偏 7~11 m）。若 xy 搜索窗只有 ±1 m，粗搜永远
    够不着真值，精配会落到伪极小——表现为"车在别处启动"（大平移/大旋转）时
    定位失败。因此级 1 必须在 xy 上开 **±reloc_xy（默认 10 m）** 的大网格，配合
    **更细的 yaw（7.5°）**，一次就能拿到 inl≈0.99 的粗解；实测 +120m 平移偏移
    从 32.7 m 误差降到 1.7 m、旋转 160° 从失败到 0.16 m。
    """
    if anchor_pos is None:
        return grid_search(T0, pts, tree, args.gate_dist,
                           np.arange(-args.reloc_z, args.reloc_z + 1e-9, 0.5),
                           np.arange(-180.0, 180.0, 15.0),
                           np.arange(-args.reloc_xy, args.reloc_xy + 1e-9, 1.0))

    p_anchor = np.asarray(anchor_pos, dtype=float)
    t_cb = T_cb[:3, 3] if T_cb is not None else np.zeros(3)
    p_coarse = _subsample(pts, 120)
    rxy = float(getattr(args, "reloc_xy", 2.0))
    # 级 1 的 xy 网格要覆盖 SC anchor 的系统性偏移（本图实测 ~8 m），
    # 但若用户显式给了很小的 reloc_xy（<3m）则尊重之（纯跟踪场景）。
    rxy1 = max(rxy, 10.0) if rxy >= 3.0 else rxy
    step1 = 2.5 if rxy1 >= 6.0 else 1.0

    # ---- 级 1：yaw 全 360°/7.5°，xy ±rxy1/step1，z ±reloc_z/1.0
    xy = np.arange(-rxy1, rxy1 + 1e-9, step1)
    dzs = np.arange(-args.reloc_z, args.reloc_z + 1e-9, 1.0)
    offs = np.array([[dx, dy, dz] for dx in xy for dy in xy for dz in dzs])
    best = None
    for yd in np.arange(0.0, 360.0, 7.5):
        R = M.rot_z(yd)
        tb = p_anchor - R @ t_cb
        P = (R @ p_coarse.T).T + tb
        inl = _vec_inlier(P, offs, tree, 0.5)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), offs[k].copy())
    a1, yd1, o1 = best
    print("      级 1: inl=%.3f  yaw=%.1f° off=(%+.1f,%+.1f,%+.1f)"
          % (a1, yd1, o1[0], o1[1], o1[2]))

    # ---- 级 2：yaw ±7.5°/1.5°，off ±2.5/0.5
    xy2 = np.arange(-2.5, 2.5 + 1e-9, 0.5)
    dz2 = np.arange(-1.0, 1.0 + 1e-9, 0.25)
    offs2 = np.array([[dx, dy, dz] for dx in xy2 for dy in xy2 for dz in dz2])
    best = None
    for yd in np.arange(yd1 - 7.5, yd1 + 7.5 + 1e-9, 1.5):
        R = M.rot_z(yd)
        tb = p_anchor - R @ t_cb
        P = (R @ p_coarse.T).T + tb
        inl = _vec_inlier(P, o1 + offs2, tree, 0.4)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), o1 + offs2[k])
    a2, yd2, o2 = best
    print("      级 2: inl=%.3f  yaw=%.1f° off=(%+.2f,%+.2f,%+.2f)"
          % (a2, yd2, o2[0], o2[1], o2[2]))

    # ---- 级 3：yaw ±1.5°/0.3°，off ±0.5/0.1，全扫描
    xy3 = np.arange(-0.5, 0.5 + 1e-9, 0.1)
    dz3 = np.arange(-0.25, 0.25 + 1e-9, 0.05)
    offs3 = np.array([[dx, dy, dz] for dx in xy3 for dy in xy3 for dz in dz3])
    best = None
    for yd in np.arange(yd2 - 1.5, yd2 + 1.5 + 1e-9, 0.3):
        R = M.rot_z(yd)
        tb = p_anchor - R @ t_cb
        P = (R @ pts.T).T + tb
        inl = _vec_inlier(P, o2 + offs3, tree, 0.4)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), o2 + offs3[k])
    a3, yd3, o3 = best
    R = M.rot_z(yd3)
    tb = p_anchor - R @ t_cb
    T3 = M.T_from_rt(R, tb + o3)
    print("      级 3: inl=%.3f  yaw=%.1f° off=(%+.2f,%+.2f,%+.2f)"
          % (a3, yd3, o3[0], o3[1], o3[2]))
    return T3, a3


def refine(T0, pts, map_pts, map_normals, tree, args, dof=None):
    """多尺度点对面精配（远到近，逐级收紧 max_dist）。

    点对面是局部优化器：初值差太远会滑到伪极小。因此**只接受变好的结果**，
    精配后 inlier 反而下降就退回初值（实测从 0.243 的粗解硬跑精配会掉到 0.06）。
    """
    T = T0
    inl0 = _inlier(T0, pts, tree, args.gate_dist)
    # 初值自身的 rms（用于"精配没改善"时也有数可报，而不是 nan）
    d0, _ = tree.query(M.transform_pts(T0, pts))
    m0 = d0 < args.gate_dist
    rms0 = float(np.sqrt((d0[m0] ** 2).mean())) if m0.sum() else float("nan")
    best = (inl0, T0, rms0)
    for md in args.fine_dist:
        T_try, inl_try, rms_try = M.point_to_plane(
            pts, map_pts, map_normals, tree, T, max_dist=md,
            iters=args.fine_iters, dof=dof)
        inl_eval = _inlier(T_try, pts, tree, args.gate_dist)
        if inl_eval > best[0]:
            best = (inl_eval, T_try, rms_try)
            T = T_try
    return best[1], best[0], best[2]


# ------------------------------------------------------------------ 数据加载
def load_prior_map(map_dir, voxel=0.3, normals_k=10, cache=True):
    """加载先验地图 + 法向。法向缓存到 npz（2.8M 点估计一次约 1~3 min）。"""
    pcd = os.path.join(map_dir, "all_downsampled_points.pcd")
    if not os.path.exists(pcd):
        raise SystemExit("找不到先验地图: %s" % pcd)
    cache_path = os.path.join("/tmp", "loc_prior_%s_v%.2f.npz"
                              % (os.path.basename(os.path.normpath(map_dir)), voxel))
    if cache and os.path.exists(cache_path):
        z = np.load(cache_path)
        print("  [cache] 先验地图 %d 点 <- %s" % (len(z["pts"]), cache_path))
        return z["pts"], z["normals"], cKDTree(z["pts"])

    t0 = time.time()
    pts = M.read_pcd_xyz(pcd)
    print("  读入 %d 点 (%.1fs)" % (len(pts), time.time() - t0))
    pts = M.voxel_downsample(pts, voxel)
    print("  体素 %.2fm -> %d 点 (%.1fs)" % (voxel, len(pts), time.time() - t0))
    normals, _ = M.estimate_features(pts, k=normals_k)
    print("  法向估计完成 (%.1fs)" % (time.time() - t0))
    tree = cKDTree(pts)
    if cache:
        np.savez_compressed(cache_path, pts=pts, normals=normals)
        print("  缓存 -> %s" % cache_path)
    return pts, normals, tree


def load_bag_scans(bag_path, scan_topic="/cloud_registered",
                   odom_topic="/aft_mapped_to_init", scan_voxel=0.25,
                   max_frames=0, odom_tol=0.06):
    """读出 (stamp, 扫描点云 camera_init 系, T_cb)，按时间同步。"""
    import rosbag
    from sensor_msgs import point_cloud2

    bag = rosbag.Bag(bag_path)
    odoms = []
    for _, msg, _ in bag.read_messages(topics=[odom_topic]):
        R = M.quat_to_R(msg.pose.pose.orientation)
        t = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z])
        odoms.append((msg.header.stamp.to_sec(), M.T_from_rt(R, t)))
    odoms.sort(key=lambda x: x[0])
    ots = np.array([o[0] for o in odoms])

    out = []
    for _, msg, _ in bag.read_messages(topics=[scan_topic]):
        if max_frames and len(out) >= max_frames:
            break
        arr = np.array(list(point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True)), dtype=np.float32)
        if len(arr) < 100:
            continue
        pts = M.voxel_downsample(arr[:, :3].astype(float), scan_voxel)
        if len(pts) < 100:
            continue
        ts = msg.header.stamp.to_sec()
        j = int(np.argmin(np.abs(ots - ts)))
        if abs(ots[j] - ts) > odom_tol:
            continue
        out.append((ts, pts, odoms[j][1]))
    bag.close()
    out.sort(key=lambda x: x[0])
    return out


# ------------------------------------------------------------------ 全局重定位
def global_reloc(frames, map_pts, map_normals, tree, sc_db, args):
    """首帧全局重定位：Scan Context 给位置候选 → 全 360° yaw + z 搜索 → 6-DOF ICP。

    为什么不能只信 Scan Context 的 yaw：实测在 map_1119_yjh_v4 上，SC 位置对
    但 yaw 偏 28°（候选帧自相似 + 列移位量化）。定位节点里 ±15° 的搜索窗
    因此永远够不着真解，表现就是"SC 命中但 ICP 只到 0.26"。
    """
    info = {"sc_dist": None, "sc_hit": False, "method": None,
            "init_inl": None, "final_inl": None}

    # ---- 1. 位置候选（锚点 = SC 给的【机体系】在 map 中的位置）
    cands = []
    if sc_db is not None:
        for i in range(min(5, len(frames))):
            ts, pts, T_cb = frames[i]
            scan_sensor = M.transform_pts(M.t_inverse(T_cb), pts)
            T_mb, dist = sc_db.query(scan_sensor, topk=10,
                                     min_dist=args.sc_min_dist)
            if T_mb is not None:
                cands.append((dist, T_mb))
                info["sc_dist"] = dist
        if cands:
            cands.sort(key=lambda x: x[0])
            info["sc_hit"] = True

    # ---- 2. 对每个候选做 360° yaw + z 粗搜 + 6-DOF 精配，取全局最优
    ts0, pts0, T_cb0 = frames[0]
    pts_use = pts0
    if args.filter_ground and len(pts0) > 50:
        sn, _ = M.estimate_features(pts0, k=min(10, len(pts0) - 1))
        fg = pts0[np.abs(sn[:, 2]) < args.ground_nz_thresh]
        if len(fg) >= 50:
            pts_use = fg

    starts = [("SC", c[1][:3, 3].copy()) for c in cands]
    if not cands:
        starts.append(("I", np.zeros(3)))   # 无 SC：假设 LIO 原点即 map 原点

    best = None
    for k, (tag, anchor) in enumerate(starts):
        print("    候选 %d (%s) 锚点=(%.1f,%.1f,%.1f):"
              % (k, tag, anchor[0], anchor[1], anchor[2]))
        T_coarse, inl_c = hierarchical_search(
            np.eye(4), pts_use, tree, args, anchor_pos=anchor, T_cb=T_cb0)
        T_fine, inl_f, rms_f = refine(T_coarse, pts_use, map_pts, map_normals,
                                      tree, args)
        print("      -> 精配 inl=%.3f rms=%.3f  T_t=(%.2f,%.2f,%.2f) yaw=%.2f°"
              % (inl_f, rms_f, T_fine[0, 3], T_fine[1, 3], T_fine[2, 3],
                 math.degrees(M.yaw_of(T_fine))))
        if best is None or inl_f > best[0]:
            best = (inl_f, rms_f, T_fine, inl_c, k)

    inl_f, rms_f, T_fine, inl_c, k = best
    info["method"] = "SC+6DOF" if k < len(cands) else "I+6DOF"
    info["init_inl"] = float(inl_c)
    info["final_inl"] = float(inl_f)
    print("  全局重定位: %s  inl=%.3f rms=%.3f  T_t=(%.2f,%.2f,%.2f) yaw=%.2f°"
          % (info["method"], inl_f, rms_f, T_fine[0, 3], T_fine[1, 3],
             T_fine[2, 3], math.degrees(M.yaw_of(T_fine))))
    return T_fine, info


# ------------------------------------------------------------------ 主流程
def run(bag_path, map_dir, args):
    print("[1/4] 先验地图")
    map_pts, map_normals, tree = load_prior_map(map_dir, args.map_voxel)

    print("[2/4] 测试数据（跨会话扫描）: %s" % bag_path)
    frames = load_bag_scans(bag_path, max_frames=args.max_frames,
                            scan_voxel=args.scan_voxel)
    if not frames:
        raise SystemExit("没读到扫描")
    print("  %d 帧, %.1fs, 平均 %.0f 点/帧"
          % (len(frames), frames[-1][0] - frames[0][0],
             np.mean([len(f[1]) for f in frames])))

    print("[3/4] Scan Context 库")
    sc_path = os.path.join(map_dir, "scan_context_db.npz")
    sc_db = SC.ScanContextDB.load(sc_path) if os.path.exists(sc_path) else None
    print("  %s" % ("已加载 %d 条描述子" % len(sc_db.poses)
                    if sc_db else "无（跳过全局重定位，用 I 做初值）"))

    print("[4/4] 全局重定位 + 逐帧跟踪")
    T_anchor, reloc_info = global_reloc(frames, map_pts, map_normals, tree,
                                        sc_db, args)

    kf = M.PoseFilter3DOF([T_anchor[0, 3], T_anchor[1, 3],
                           math.degrees(M.yaw_of(T_anchor))]) \
        if args.use_filter else None

    records = []
    n_match = 0
    match_every = max(1, int(round(1.0 / (args.match_hz * 0.1))))
    last_T = T_anchor.copy()

    for i, (ts, pts, T_cb) in enumerate(frames):
        do_match = (i % match_every == 0)
        inlier = rms = float("nan")
        if do_match:
            pts_use = pts
            if args.filter_ground and len(pts) > 50:
                sn, _ = M.estimate_features(pts, k=min(10, len(pts) - 1))
                fg = pts[np.abs(sn[:, 2]) < args.ground_nz_thresh]
                if len(fg) >= 50:
                    pts_use = fg
            n_match += 1
            # 局部子图：以"上次配准位姿 * 当前 LIO 位姿"为中心取球
            pose_pred = M.compose(last_T, T_cb)
            lidx = tree.query_ball_point(pose_pred[:3, 3], args.local_radius)
            if len(lidx) >= 200:
                lpts, lnrm = map_pts[lidx], map_normals[lidx]
                ltree = cKDTree(lpts)
            else:
                lpts, lnrm, ltree = map_pts, map_normals, tree
            T_new, inlier, rms = refine(last_T, pts_use, lpts, lnrm, ltree, args,
                                        dof=args.fine_dof)
            ok = (inlier >= args.lost_inlier and rms <= args.max_rms)
            if ok:
                if kf is not None:
                    z = [T_new[0, 3], T_new[1, 3], math.degrees(M.yaw_of(T_new))]
                    r_trans = max(rms, 0.05) ** 2
                    r_yaw = max(1.0, (1.0 - inlier) * 8.0) ** 2
                    if kf.update(z, r_trans, r_yaw):
                        # x/y/yaw 走滤波器；z 直接跟随配准（地图 z 漂移不可观测，
                        # 强行锁 z 会把误差全推到 xy 上）
                        last_T = M.T_from_rt(M.rot_z(kf.x[2]),
                                             [kf.x[0], kf.x[1], T_new[2, 3]])
                    else:
                        kf.soften()
                else:
                    last_T = T_new
        pose_map = M.compose(last_T, T_cb)
        records.append({
            "i": i, "t": ts - frames[0][0], "matched": bool(do_match),
            "inlier": inlier, "rms": rms,
            "T": last_T.copy(), "T_cb": T_cb.copy(),
            "pose": pose_map,
        })
        if i % 100 == 0:
            print("    %4d/%d  t=%7.1fs  T_t=(%7.2f,%7.2f,%6.2f)  yaw=%7.2f°  inl=%.2f"
                  % (i, len(frames), ts - frames[0][0], last_T[0, 3],
                     last_T[1, 3], last_T[2, 3], math.degrees(M.yaw_of(last_T)),
                     inlier))

    return records, reloc_info, (map_pts, map_normals, tree)


# ------------------------------------------------------------------ 评价
def evaluate(records, reloc_info, args):
    Ts = np.array([r["T"] for r in records])
    tr = Ts[:, :3, 3]
    yaw = np.unwrap(np.array([M.yaw_of(T) for T in Ts]))

    t_med = np.median(tr, axis=0)
    yaw_med = float(np.median(yaw))
    d_xy = np.hypot(tr[:, 0] - t_med[0], tr[:, 1] - t_med[1])
    d_z = np.abs(tr[:, 2] - t_med[2])
    d_yaw = np.degrees(np.abs(yaw - yaw_med))

    matched = [r for r in records if r["matched"] and not math.isnan(r["inlier"])]
    inl = np.array([r["inlier"] for r in matched])
    rms = np.array([r["rms"] for r in matched])

    poses = np.array([r["pose"][:3, 3] for r in records])
    path_len = float(np.sum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)))

    # 输出轨迹相对"T 恒定"假设的畸变（用 x/y 中位 + yaw 中位重构刚体轨迹）
    T_ref = np.eye(4)
    T_ref[:3, :3] = M.rot_z(math.degrees(yaw_med))
    T_ref[:3, 3] = [t_med[0], t_med[1], t_med[2]]
    rigid = np.array([M.compose(T_ref, r["T_cb"])[:3, 3] for r in records])
    distort = np.linalg.norm(poses[:, :2] - rigid[:, :2], axis=1)

    # 连续失效段
    lost_runs = []
    run_start = None
    for k, r in enumerate(records):
        bad = (r["matched"] and (math.isnan(r["inlier"])
                                 or r["inlier"] < args.lost_inlier))
        if bad and run_start is None:
            run_start = k
        elif not bad and run_start is not None:
            lost_runs.append((run_start, k - 1))
            run_start = None
    if run_start is not None:
        lost_runs.append((run_start, len(records) - 1))

    conv = float("nan")
    for k in range(len(records)):
        if d_xy[k] < 0.5:
            conv = records[k]["t"]
            break

    return {
        "frames": len(records),
        "duration_s": records[-1]["t"],
        "n_match": len(matched),
        "path_len_m": path_len,
        "reloc": reloc_info,
        "T_median": {"x": float(t_med[0]), "y": float(t_med[1]),
                     "z": float(t_med[2]),
                     "yaw_deg": math.degrees(yaw_med)},
        "T_stability": {
            "xy_p50": float(np.percentile(d_xy, 50)),
            "xy_p95": float(np.percentile(d_xy, 95)),
            "xy_max": float(d_xy.max()),
            "z_p50": float(np.percentile(d_z, 50)),
            "z_p95": float(np.percentile(d_z, 95)),
            "z_max": float(d_z.max()),
            "yaw_p50": float(np.percentile(d_yaw, 50)),
            "yaw_p95": float(np.percentile(d_yaw, 95)),
            "yaw_max": float(d_yaw.max()),
        },
        "inlier": {"p50": float(np.percentile(inl, 50)),
                   "p05": float(np.percentile(inl, 5)),
                   "min": float(inl.min()),
                   "mean": float(inl.mean())},
        "rms": {"p50": float(np.percentile(rms, 50)),
                "p95": float(np.percentile(rms, 95)),
                "max": float(rms.max())},
        "distortion_vs_rigid": {"p95": float(np.percentile(distort, 95)),
                                "max": float(distort.max())},
        "lost_runs": lost_runs,
        "lost_frac": float(sum(b - a + 1 for a, b in lost_runs)
                           / max(len(records), 1)),
        "converge_s": conv,
    }


def report(res, path=None):
    L = []

    def out(s=""):
        L.append(s)
        print(s)

    out("=" * 78)
    out("跨会话先验地图定位结果（6-DOF）")
    out("=" * 78)
    r = res["reloc"]
    out("全局重定位   : %s  (SC dist=%s, 初值 inl=%s, 精配 inl=%s)"
        % (r["method"] or "-",
           "%.3f" % r["sc_dist"] if r["sc_dist"] is not None else "-",
           "%.3f" % r["init_inl"] if r["init_inl"] is not None else "-",
           "%.3f" % r["final_inl"] if r["final_inl"] is not None else "-"))
    out("帧数/时长    : %d 帧 / %.1f s" % (res["frames"], res["duration_s"]))
    out("里程         : %.1f m" % res["path_len_m"])
    out("配准次数     : %d" % res["n_match"])
    out("收敛时间     : %s" % ("%.1f s" % res["converge_s"]
                              if not math.isnan(res["converge_s"]) else "未收敛"))
    out("")
    out("T_map_camera_init（应恒为常量 → 定位是否成立的核心证据）")
    tm = res["T_median"]
    out("  中位数      : x=%.3f y=%.3f z=%.3f yaw=%.2f°"
        % (tm["x"], tm["y"], tm["z"], tm["yaw_deg"]))
    s = res["T_stability"]
    out("  平移波动 xy : p50=%.3f p95=%.3f max=%.3f m  ← 硬指标"
        % (s["xy_p50"], s["xy_p95"], s["xy_max"]))
    out("  航向波动    : p50=%.3f p95=%.3f max=%.3f°  ← 硬指标"
        % (s["yaw_p50"], s["yaw_p95"], s["yaw_max"]))
    out("  竖向波动 z  : p50=%.3f p95=%.3f max=%.3f m  ← 地图 z 漂移，不可观测"
        % (s["z_p50"], s["z_p95"], s["z_max"]))
    out("")
    out("配准质量")
    i = res["inlier"]
    out("  inlier      : mean=%.3f p50=%.3f p05=%.3f min=%.3f"
        % (i["mean"], i["p50"], i["p05"], i["min"]))
    m = res["rms"]
    out("  rms         : p50=%.3f p95=%.3f max=%.3f m"
        % (m["p50"], m["p95"], m["max"]))
    out("")
    out("输出轨迹相对「T 恒定」的畸变: p95=%.3f max=%.3f m"
        % (res["distortion_vs_rigid"]["p95"], res["distortion_vs_rigid"]["max"]))
    out("失效段       : %d 段, 占 %.2f%% 帧"
        % (len(res["lost_runs"]), 100.0 * res["lost_frac"]))
    for a, b in res["lost_runs"][:10]:
        out("    帧 %d..%d" % (a, b))
    if path:
        with open(path, "w") as fh:
            fh.write("\n".join(L) + "\n")
        print("报告 -> %s" % path)
    return L


def write_outputs(records, out_csv, out_tum):
    if out_csv:
        with open(out_csv, "w") as fh:
            fh.write("i,t,matched,inlier,rms,Tx,Ty,Tz,Tyaw_deg,px,py,pz\n")
            for r in records:
                fh.write("%d,%.4f,%d,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n" % (
                    r["i"], r["t"], 1 if r["matched"] else 0,
                    "" if math.isnan(r["inlier"]) else "%.4f" % r["inlier"],
                    "" if math.isnan(r["rms"]) else "%.4f" % r["rms"],
                    r["T"][0, 3], r["T"][1, 3], r["T"][2, 3],
                    math.degrees(M.yaw_of(r["T"])),
                    r["pose"][0, 3], r["pose"][1, 3], r["pose"][2, 3]))
        print("逐帧 CSV -> %s" % out_csv)
    if out_tum:
        with open(out_tum, "w") as fh:
            fh.write("# t x y z qx qy qz qw\n")
            for r in records:
                q = R_to_quat(r["pose"][:3, :3])
                p = r["pose"][:3, 3]
                fh.write("%.6f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n"
                         % (r["t"], p[0], p[1], p[2], q[0], q[1], q[2], q[3]))
        print("轨迹 TUM -> %s" % out_tum)


def main(argv=None):
    ap = argparse.ArgumentParser(description="跨会话先验地图定位评测（6-DOF）")
    ap.add_argument("--map", required=True, help="先验地图目录")
    ap.add_argument("--bag", required=True, help="测试 bag（不同会话）")
    ap.add_argument("--map-voxel", type=float, default=0.3)
    ap.add_argument("--scan-voxel", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0)
    # 跟踪
    ap.add_argument("--match-hz", type=float, default=2.0)
    ap.add_argument("--local-radius", type=float, default=60.0)
    ap.add_argument("--fine-dist", type=float, nargs="+", default=[0.8, 0.5, 0.3],
                    help="精配多尺度 max_dist 序列（远到近）")
    ap.add_argument("--fine-iters", type=int, default=30)
    ap.add_argument("--fine-dof", type=int, nargs="*", default=None,
                    help="精配自由度子集（0:3=旋转, 3:6=平移）；默认 6-DOF")
    # 全局重定位搜索
    ap.add_argument("--sc-min-dist", type=float, default=0.45)
    ap.add_argument("--reloc-z", type=float, default=3.0, help="z 搜索半径 (m)")
    ap.add_argument("--reloc-z-step", type=float, default=0.5)
    ap.add_argument("--reloc-yaw-step", type=float, default=5.0)
    ap.add_argument("--reloc-xy", type=float, default=2.0, help="xy 微调半径 (m)")
    ap.add_argument("--reloc-xy-step", type=float, default=1.0)
    # 判据
    ap.add_argument("--gate-dist", type=float, default=0.4,
                    help="网格粗搜打分用的内点距离 (m)")
    ap.add_argument("--lost-inlier", type=float, default=0.30)
    ap.add_argument("--max-rms", type=float, default=0.30)
    ap.add_argument("--filter-ground", action="store_true", default=True)
    ap.add_argument("--no-filter-ground", dest="filter_ground", action="store_false")
    ap.add_argument("--ground-nz-thresh", type=float, default=0.7)
    ap.add_argument("--use-filter", action="store_true", default=True)
    ap.add_argument("--no-filter", dest="use_filter", action="store_false")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-tum", default=None)
    ap.add_argument("--out-report", default=None)
    ap.add_argument("--out-json", default="/tmp/loc_crosssession_result.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    records, reloc_info, _ = run(args.bag, args.map, args)
    res = evaluate(records, reloc_info, args)
    report(res, args.out_report)
    write_outputs(records, args.out_csv, args.out_tum)
    print("\n总耗时 %.1f s" % (time.time() - t0))
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
        print("JSON -> %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
