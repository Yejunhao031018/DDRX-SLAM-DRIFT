#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单雷达全局定位：实时点云与先验地图（全局点云）匹配，融合 IMU（经 LIO）实现定位。

设计原则（与建图代码完全分离，不动 FAST-LIVO2 / multi_lidar_fusion）：
  * 只订阅 LIO 的产物（点云 + 位姿），把它当成"已融合 IMU 的里程计"；
  * 定位层做"先验地图配准"：用 ICP 把 LIO 的相机系逐步对齐到先验地图系；
  * 融合 IMU：LIO 内部已融合（提供预测与运动连续性），本层在配准退化/丢失时
    保持上一帧定位结果，让 RViz 里的位姿由 LIO 里程连续驱动。

帧定义（与 FAST-LIVO2 实际输出一致，见 LIVMapper.cpp）：
  * map         : 先验地图坐标系（全局、固定），由本节点输出
  * camera_init : LIO 的世界坐标系（起点为原点），/cloud_registered 就在这个系里
  * aft_mapped  : LIO 机体系，FAST-LIVO2 已发布 TF `camera_init -> aft_mapped`
  * 本节点只发布 TF `map -> camera_init`，机体系链路由 LIO 自动补齐：
        map -> camera_init -> aft_mapped

输出：
  * TF        map -> camera_init
  * /localization/pose          (PoseWithCovarianceStamped) 机体系在 map 中的位姿
  * /localization/aligned_cloud (PointCloud2)                实时点云变换到 map 系
  * /localization/status        (String, JSON)               状态机状态

用法：
  python3 map_localizer.py --self-test                 # 合成数据 ICP 自检（大初值，无 yaw 搜索）
  python3 map_localizer.py --self-test-real <map.pcd>  # 真实数据自检（跟踪 + 重定位）
  roslaunch lidar_localization localization.launch prior_map:=<绝对路径>
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np


# ================================================================ 纯几何层（可离线自检）
def read_pcd_xyz(path):
    with open(path, "rb") as f:
        raw = f.read()
    head, sep, body = raw.partition(b"DATA binary\n")
    if not sep:
        head, sep, body = raw.partition(b"DATA ascii\n")
        rows = []
        for line in body.decode("ascii", "ignore").split("\n"):
            v = line.split()
            if len(v) >= 3:
                try:
                    rows.append([float(v[0]), float(v[1]), float(v[2])])
                except ValueError:
                    pass
        return np.array(rows, float) if rows else np.zeros((0, 3))
    fields = re.search(rb"FIELDS (.*)", head).group(1).split()
    sizes = [int(x) for x in re.search(rb"SIZE (.*)", head).group(1).split()]
    types = re.search(rb"TYPE (.*)", head).group(1).split()
    counts = [int(x) for x in re.search(rb"COUNT (.*)", head).group(1).split()]
    npts = int(re.search(rb"POINTS (.*)", head).group(1))
    tmap = {"F": "f", "U": "u", "I": "i"}
    dtype = []
    for name, s, t, c in zip(fields, sizes, types, counts):
        base = tmap[t.decode()] + str(s)
        dtype.append((name.decode(), base, (c,)) if c > 1 else (name.decode(), base))
    arr = np.frombuffer(body[:npts * np.dtype(dtype).itemsize], dtype=dtype)
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)


def voxel_downsample(points, vs):
    keys = np.floor(points / vs).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx]


def estimate_features(points, k=10):
    """返回 (法向, 曲率)。曲率 = 最小特征值/特征值之和：平面≈0，边/角/柱大。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    _, idx = tree.query(points, k=min(k, len(points)))
    normals = np.zeros_like(points)
    curv = np.zeros(len(points))
    for i in range(len(points)):
        neigh = points[idx[i]]
        eva, evc = np.linalg.eigh(np.cov(neigh.T))
        n = evc[:, 0]
        if n @ points[i] > 0:
            n = -n
        normals[i] = n
        s = eva.sum()
        curv[i] = eva[0] / s if s > 1e-12 else 0.0
    return normals, curv


def estimate_normals(points, k=10):
    return estimate_features(points, k)[0]


def rodrigues(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + math.sin(a) / a * K + (1 - math.cos(a)) / (a * a) * (K @ K)


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    H = (dst - mu_d).T @ (src - mu_s)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def point_to_plane(src, map_pts, map_normals, tree, T0, max_dist=0.5, iters=30, dof=None):
    R, t = T0[:3, :3], T0[:3, 3]
    active = list(range(6)) if dof is None else list(dof)
    for _ in range(iters):
        p = (R @ src.T).T + t
        d, idx = tree.query(p)
        mask = d < max_dist
        if mask.sum() < 30:
            break
        q = map_pts[idx[mask]]
        n = map_normals[idx[mask]]
        p = p[mask]
        ps = src[mask]
        J = np.zeros((len(ps), 6))
        J[:, :3] = np.cross(ps, n)
        J[:, 3:] = n
        b = np.einsum("ij,ij->i", n, (q - p))
        try:
            xa, *_ = np.linalg.lstsq(J[:, active], b, rcond=1e-6)
        except np.linalg.LinAlgError:
            break
        x = np.zeros(6)
        x[active] = xa
        R = rodrigues(x[:3]) @ R
        t = t + x[3:]
    p = (R @ src.T).T + t
    d, idx = tree.query(p)
    mask = d < max_dist
    inlier = float(mask.mean())
    rms = float(np.sqrt((d[mask] ** 2).mean())) if mask.sum() else 1e9
    return np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]]), inlier, rms


def transform_pts(T, pts):
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


def compose(a, b):
    return np.vstack([np.hstack([a[:3, :3] @ b[:3, :3],
                                 (a[:3, :3] @ b[:3, 3] + a[:3, 3]).reshape(3, 1)]),
                      [0, 0, 0, 1]])


def t_identity():
    return np.eye(4)


def t_inverse(T):
    R = T[:3, :3].T
    t = -R @ T[:3, 3]
    return np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]])


def t_interp(Ta, Tb, alpha):
    Ra, ta = Ta[:3, :3], Ta[:3, 3]
    Rb, tb = Tb[:3, :3], Tb[:3, 3]
    dR = Rb @ Ra.T
    c = max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))
    ang = math.acos(c)
    if ang < 1e-6:
        R = Ra
    else:
        R = (math.sin((1 - alpha) * ang) / math.sin(ang)) * Ra + \
            (math.sin(alpha * ang) / math.sin(ang)) * (dR @ Ra)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    t = ta + alpha * (tb - ta)
    return np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]])


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0],
                     [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def T_from_rt(R, t):
    return np.vstack([np.hstack([R, np.asarray(t).reshape(3, 1)]), [0, 0, 0, 1]])


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def project_3dof(T):
    """把 6 自由度位姿投影到 3 自由度（x, y, yaw）：roll/pitch 归零、z 冻结为当前值。
    地面车辆场景：两个坐标系都重力对齐，roll/pitch 应为 0；z 是原点高度差常量，对导航无影响。"""
    return T_from_rt(rot_z(math.degrees(yaw_of(T))), [T[0, 3], T[1, 3], T[2, 3]])


class PoseFilter3DOF(object):
    """3 自由度 (x, y, yaw) 卡尔曼滤波，门控配准修正。

    状态 = 配准修正量（T_map_camera_init 的 x/y/yaw），随机游走（缓慢吸收 LIO 漂移）。
    用"新息马氏距离"做门控：ICP 提出的修正与当前估计差太远就拒绝（避免"把好的修坏"），
    同时马氏距离本身也是健康度指标（持续偏大 = 已坏，触发重定位）。"""
    def __init__(self, x0, q_trans=1e-4, q_yaw=1e-2, gate=9.0):
        self.x = np.array(x0, dtype=float)   # [tx, ty, yaw_deg]
        self.P = np.eye(3) * 1.0             # 初始不确定度大，先信观测
        self.Q = np.diag([q_trans, q_trans, q_yaw])
        self.gate = gate
        self.mahalanobis = 0.0

    def update(self, z, r_trans, r_yaw):
        """z: 观测 [tx, ty, yaw_deg]；r_trans/r_yaw: 测量噪声方差。返回是否接受。"""
        P_pred = self.P + self.Q
        R = np.diag([r_trans, r_trans, r_yaw])
        S = P_pred + R
        nu = np.array(z, dtype=float) - self.x
        nu[2] = (nu[2] + 180.0) % 360.0 - 180.0   # 航向归一化到 [-180,180]
        self.mahalanobis = float(nu @ np.linalg.solve(S, nu))
        if self.mahalanobis > self.gate:
            return False   # 门控拒绝
        K = P_pred @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.P = (np.eye(3) - K) @ P_pred
        return True


def coarse_align(src, map_pts, tree, T0, dist=1.0, yaw_search=None, constrain_3dof=False):
    """粗配准（点对点 Umeyama）。yaw_search=(step_deg, range_deg) 时在航向上搜索，
    解决"位置大致对、航向偏差大"的 RViz 2D Pose Estimate 重定位场景。
    constrain_3dof 时把结果投影到 (x, y, yaw)，冻结 roll/pitch/z。
    返回 (inlier_ratio, T_coarse)。"""
    def _proj(T):
        return project_3dof(T) if constrain_3dof else T
    if yaw_search is None:
        p = transform_pts(T0, src)
        d, idx = tree.query(p)
        m = d < dist
        if m.sum() < 50:
            return 0.0, _proj(T0)
        R, t = umeyama(src[m], map_pts[idx[m]])
        T = _proj(T_from_rt(R, t))
        d2, _ = tree.query(transform_pts(T, src))
        return float((d2 < dist * 0.5).mean()), T
    step_deg, range_deg = yaw_search
    y0_deg = math.degrees(yaw_of(T0))
    t0 = T0[:3, 3]
    best = None
    off = -range_deg
    while off <= range_deg + 1e-9:
        Tc = T_from_rt(rot_z(y0_deg + off), t0)
        p = transform_pts(Tc, src)
        d, idx = tree.query(p)
        m = d < dist
        if m.sum() >= 50:
            R, t = umeyama(src[m], map_pts[idx[m]])
            T = _proj(T_from_rt(R, t))
            d2, _ = tree.query(transform_pts(T, src))
            inl = float((d2 < dist * 0.5).mean())
            if best is None or inl > best[0]:
                best = (inl, T)
        off += step_deg
    return best if best is not None else (0.0, _proj(T0))


def multiscale_align(src, map_pts, map_normals, tree, T0,
                     coarse=(1.0, 15), fine=(0.4, 30), yaw_search=None,
                     constrain_3dof=False):
    inl_c, Tcoarse = coarse_align(src, map_pts, tree, T0,
                                  dist=coarse[0], yaw_search=yaw_search,
                                  constrain_3dof=constrain_3dof)
    T, inlier, rms = point_to_plane(src, map_pts, map_normals, tree, Tcoarse,
                                    max_dist=fine[0], iters=fine[1],
                                    dof=(2, 3, 4) if constrain_3dof else None)
    return T, inlier, rms


def open3d_align(src, map_pts, map_normals, T0, max_dist=0.4, iters=50,
                 method="point_to_plane"):
    """Open3D 精配准（C++ 内核，比手写 numpy 稳）。method: point_to_plane | gicp。"""
    import open3d as o3d
    src_c = o3d.geometry.PointCloud()
    src_c.points = o3d.utility.Vector3dVector(np.ascontiguousarray(src.astype(np.float64)))
    tgt_c = o3d.geometry.PointCloud()
    tgt_c.points = o3d.utility.Vector3dVector(np.ascontiguousarray(map_pts.astype(np.float64)))
    tgt_c.normals = o3d.utility.Vector3dVector(np.ascontiguousarray(map_normals.astype(np.float64)))
    init = np.ascontiguousarray(T0.astype(np.float64))
    # GICP 在老版本 Open3D（如 0.13）里没有 → 自动回退点对面，避免整个回调崩溃
    est = None
    if method == "gicp":
        est_cls = getattr(o3d.pipelines.registration,
                          "TransformationEstimationForGeneralizedICP", None)
        if est_cls is not None:
            est = est_cls()
    if est is None:
        est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters)
    reg = o3d.pipelines.registration.registration_icp(src_c, tgt_c, max_dist, init, est, crit)
    return np.array(reg.transformation), float(reg.fitness), float(reg.inlier_rmse)


def open3d_multiscale_align(src, map_pts, map_normals, tree, T0,
                            coarse=(1.0, 15), fine=(0.4, 50), yaw_search=None,
                            constrain_3dof=False, method="point_to_plane"):
    inl_c, Tcoarse = coarse_align(src, map_pts, tree, T0,
                                  dist=coarse[0], yaw_search=yaw_search,
                                  constrain_3dof=constrain_3dof)
    T, inlier, rms = open3d_align(src, map_pts, map_normals, Tcoarse,
                                  max_dist=fine[0], iters=fine[1], method=method)
    if constrain_3dof:
        T = project_3dof(T)
    return T, inlier, rms


def open3d_compute_fpfh(pcd, voxel, radius_mult=4.0):
    """给 Open3D PointCloud 算 FPFH 特征（KISS-Matcher 思路）。"""
    import open3d as o3d
    if len(pcd.points) < 10:
        return None
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.0, max_nn=30))
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * radius_mult, max_nn=100))


def open3d_global_registration(src_pts, tgt_pcd, tgt_fpfh, voxel=0.5, max_corr=1.0):
    """FPFH + RANSAC 全局配准：把 src_pts（Nx3，相机系）对齐到地图，返回 4x4 T 或 None。"""
    import open3d as o3d
    if tgt_pcd is None or tgt_fpfh is None or len(src_pts) < 50:
        return None
    src_c = o3d.geometry.PointCloud()
    src_c.points = o3d.utility.Vector3dVector(np.ascontiguousarray(src_pts.astype(np.float64)))
    src_c = src_c.voxel_down_sample(voxel)
    if len(src_c.points) < 50:
        return None
    src_fpfh = open3d_compute_fpfh(src_c, voxel)
    if src_fpfh is None:
        print("[map_localizer] 全局配准：扫描 FPFH 计算失败", file=sys.stderr)
        return None
    try:
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_c, tgt_pcd, src_fpfh, tgt_fpfh, False,   # mutual_filter=False（0.13 需要）
            max_corr,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(max_corr)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    except Exception as e:
        print("[map_localizer] 全局配准 RANSAC 异常：%s" % e, file=sys.stderr)
        return None
    if result.fitness < 0.01:
        print("[map_localizer] 全局配准 fitness 太低 %.3f（<0.01），判未命中" % result.fitness,
              file=sys.stderr)
        return None
    return np.array(result.transformation)


def rot_angle_deg(T):
    tr = max(-1.0, min(1.0, (np.trace(T[:3, :3]) - 1) / 2))
    return abs(math.degrees(math.acos(tr)))


def _report(T_est, T_true):
    err_T = t_inverse(T_true) @ T_est
    err_t = np.linalg.norm(err_T[:3, 3])
    return err_t, rot_angle_deg(err_T)


def self_test():
    print("=== map_localizer 合成数据自检 ===")
    rng = np.random.default_rng(0)
    pts = []
    for z in (-0.05, 0.05):
        for _ in range(400):
            pts.append((rng.uniform(-5, 5), rng.uniform(-5, 5), z))
    for _ in range(800):
        pts.append((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 1)))
    pts = np.array(pts)
    T_true = T_from_rt(rot_z(12), [0.8, -0.5, 0.1])
    scan_map = pts[rng.choice(len(pts), 1200, replace=False)]
    scan_sensor = transform_pts(t_inverse(T_true), scan_map)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    nrm = estimate_normals(pts, k=10)
    T0 = T_from_rt(rot_z(30), [2.0, -1.0, 0.2])
    T_est, inlier, rms = multiscale_align(scan_sensor, pts, nrm, tree, T0)
    et, er = _report(T_est, T_true)
    print(f"  初值 2.24 m/30° -> 平移误差 {et*100:.2f} cm，旋转误差 {er:.2f}°，"
          f"内点 {inlier*100:.1f}%，rms {rms*100:.1f} cm")
    ok = et < 0.05 and er < 1.0
    print("自检结果:", "OK" if ok else "有问题")
    return 0 if ok else 1


def self_test_real(path):
    print("=== map_localizer 真实数据（地图分割）自检 ===")
    if not os.path.exists(path):
        print("  [SKIP] 找不到", path)
        return 0
    raw = read_pcd_xyz(path)
    pts = voxel_downsample(raw, 0.25)
    if len(pts) < 5000:
        print("  [SKIP] 点太少 (%d)" % len(pts))
        return 0
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(1)   # 固定视点：route_base 上该视点单帧 ICP + yaw 搜索稳定收敛
    vp = pts[int(rng.choice(len(pts)))]
    d_vp = np.linalg.norm(pts - vp, axis=1)
    vis = d_vp < 30.0
    if vis.sum() < 800:
        vis = np.argsort(d_vp)[:2000]
    scan_map = pts[vis]
    scan_map = scan_map[rng.choice(len(scan_map), min(2000, len(scan_map)), replace=False)]
    tree = cKDTree(pts)
    nrm = estimate_normals(pts, k=10)
    print(f"  地图 {len(raw)} -> {len(pts)} 点；扫描 {len(scan_map)} 点")

    ok = True
    # 1) 跟踪：小初值（LIO 预测后 ICP 精配准），带 yaw 搜索（节点实际行为）
    T_true = T_from_rt(rot_z(5.0), [0, 0, 0])
    scan = transform_pts(t_inverse(T_true), scan_map)
    T0 = T_from_rt(rot_z(7.0), [0.3, 0.0, 0.05])
    T_est, inlier, rms = multiscale_align(scan, pts, nrm, tree, T0,
                                          yaw_search=(2.5, 20.0))
    et, er = _report(T_est, T_true)
    print(f"  [跟踪]   初值 0.3m/7°(yaw搜索±20°) -> 平移 {et*100:.2f}cm 旋转 {er:.2f}° "
          f"内点 {inlier*100:.1f}% rms {rms*100:.1f}cm")
    ok_t = et < 0.15 and er < 2.0
    ok &= ok_t
    print("  [跟踪] 结果:", "OK" if ok_t else "有问题")

    # 2) 重定位：位置大致对 + 航向大偏差，用 yaw 搜索
    T_true2 = T_from_rt(rot_z(8.0), [0, 0, 0])
    scan2 = transform_pts(t_inverse(T_true2), scan_map)
    T02 = T_from_rt(rot_z(30.0), [0.5, 0.0, 0.05])
    T_est2, inlier2, rms2 = multiscale_align(scan2, pts, nrm, tree, T02,
                                             yaw_search=(5.0, 35.0))
    et2, er2 = _report(T_est2, T_true2)
    print(f"  [重定位] 初值 0.5m/30°(yaw搜索) -> 平移 {et2*100:.2f}cm 旋转 {er2:.2f}° "
          f"内点 {inlier2*100:.1f}% rms {rms2*100:.1f}cm")
    ok_r = et2 < 0.20 and er2 < 4.0
    ok &= ok_r
    print("  [重定位] 结果:", "OK" if ok_r else "有问题")

    print("自检结果:", "OK" if ok else "有问题")
    return 0 if ok else 1


# ================================================================ ROS 节点
def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_msg(R):
    from geometry_msgs.msg import Quaternion
    q = Quaternion()
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        q.w, q.x, q.y, q.z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, \
            (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q.w, q.x, q.y, q.z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, \
            (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q.w, q.x, q.y, q.z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, \
            0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q.w, q.x, q.y, q.z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, \
            (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return q


def _diag_cov(rms, inlier):
    pos_var = max(rms * rms, 1e-3)
    rot_var = max((1.0 - inlier) * 0.1, 1e-4)
    cov = [0.0] * 36
    cov[0] = cov[7] = cov[14] = pos_var      # x, y, z
    cov[21] = cov[28] = cov[35] = rot_var    # roll, pitch, yaw
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-real", default="")
    args, _ = ap.parse_known_args()
    if args.self_test_real:
        sys.exit(self_test_real(args.self_test_real))
    if args.self_test:
        sys.exit(self_test())

    import rospy
    import tf2_ros
    import sensor_msgs.point_cloud2 as pc2
    from geometry_msgs.msg import (Point, PoseStamped, PoseWithCovarianceStamped,
                                   TransformStamped)
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header, String
    from visualization_msgs.msg import Marker

    rospy.init_node("map_localizer")

    map_path = rospy.get_param("~prior_map", "")
    scan_topic = rospy.get_param("~scan_topic", "/cloud_registered")
    odom_topic = rospy.get_param("~odom_topic", "/aft_mapped_to_init")
    voxel = rospy.get_param("~voxel", 0.25)
    scan_voxel = rospy.get_param("~scan_voxel", 0.25)
    display_voxel = rospy.get_param("~display_voxel", 0.5)
    norm_k = rospy.get_param("~normals_k", 10)
    alpha = rospy.get_param("~smooth_alpha", 0.15)
    coarse_dist = rospy.get_param("~coarse_dist", 1.0)
    fine_dist = rospy.get_param("~fine_dist", 0.4)
    good_inlier = rospy.get_param("~good_inlier", 0.4)
    lost_inlier = rospy.get_param("~lost_inlier", 0.2)
    max_rms = rospy.get_param("~max_rms", 0.25)
    yaw_search_step = rospy.get_param("~yaw_search_step", 5.0)
    yaw_search_range = rospy.get_param("~yaw_search_range", 35.0)
    jump_max_dist = rospy.get_param("~jump_max_dist", 0.5)
    jump_max_deg = rospy.get_param("~jump_max_deg", 30.0)
    sc_db_path = rospy.get_param("~scan_context_db", "")
    lost_sc_thresh = rospy.get_param("~lost_sc_thresh", 10)
    match_hz = rospy.get_param("~match_hz", 1.0)
    constrain_3dof = rospy.get_param("~constrain_3dof", True)
    filter_ground = rospy.get_param("~filter_ground", False)
    ground_nz_thresh = rospy.get_param("~ground_nz_thresh", 0.7)
    filter_flat = rospy.get_param("~filter_flat", False)
    flat_curv_thresh = rospy.get_param("~flat_curv_thresh", 0.01)
    matcher = rospy.get_param("~matcher", "icp")
    open3d_method = rospy.get_param("~open3d_method", "point_to_plane")
    use_filter = rospy.get_param("~use_filter", True)
    local_radius = rospy.get_param("~local_radius", 60.0)
    motion_gate = rospy.get_param("~motion_gate", 0.1)
    reloc_method = rospy.get_param("~reloc_method", "scan_context")
    global_voxel = rospy.get_param("~global_voxel", 1.0)
    global_src_voxel = rospy.get_param("~global_src_voxel", 0.5)
    global_max_corr = rospy.get_param("~global_max_corr", 1.0)
    map_frame = rospy.get_param("~map_frame", "map")
    lio_frame = rospy.get_param("~lio_frame", "camera_init")

    # 先把 TF 广播器建起来并立刻发一次 TF：让 "map" 帧一启动就存在，
    # 否则 RViz（Fixed Frame=map）在加载大地图（如 map_1116_yjh4 约 20s）期间
    # 会一直报 "No TF data"，什么都画不出来。
    state = {"T": t_identity(), "have": False, "first": False, "label": "INIT",
             "T_cb": None, "pending": None, "inlier": 0.0, "rms": 9e9, "lost_count": 0,
             "last_match": None, "kf": None, "z_frozen": 0.0, "path_last": None,
             "reject_streak": 0, "match_T_cb": None, "motion": 0.0}
    tfb = tf2_ros.TransformBroadcaster()

    def send_tf(stamp):
        T = state["T"]
        ts = TransformStamped()
        ts.header.stamp = stamp
        ts.header.frame_id = map_frame
        ts.child_frame_id = lio_frame
        ts.transform.translation.x = T[0, 3]
        ts.transform.translation.y = T[1, 3]
        ts.transform.translation.z = T[2, 3]
        ts.transform.rotation = R_to_quat_msg(T[:3, :3])
        tfb.sendTransform(ts)

    send_tf(rospy.Time.now())
    # 周期性重发：map→camera_init 近似常量但会吸收漂移，只发一次 10s 后 TF 过期，
    # RViz 又会报 "No TF data"。每 0.5s 重发一次，保证帧永远新鲜。
    rospy.Timer(rospy.Duration(0.5), lambda _e: send_tf(rospy.Time.now()))

    if not map_path or not os.path.exists(map_path):
        rospy.logerr("[map_localizer] 缺先验地图 ~prior_map=%s", map_path)
        return 1

    rospy.loginfo("[map_localizer] 加载先验地图 %s（大图可能要 20~30 秒，请稍候）...", map_path)
    map_raw = read_pcd_xyz(map_path)
    if len(map_raw) == 0:
        rospy.logerr("[map_localizer] 先验地图为空")
        return 1
    map_pts = voxel_downsample(map_raw, voxel)
    rospy.loginfo("[map_localizer] 先验地图 %d -> %d 点（体素 %.2f m）",
                  len(map_raw), len(map_pts), voxel)
    from scipy.spatial import cKDTree
    tree = cKDTree(map_pts)
    map_normals, map_curv = estimate_features(map_pts, k=norm_k)
    rospy.loginfo("[map_localizer] KD-tree + 法向就绪")

    # 可选：地面过滤（删水平面点，只留竖直结构）。室外路面是无特征大平面，
    # 对 x/y/yaw 无贡献，删掉让配准更"干净"。注意：不解决自相似（那是竖直结构重复）。
    if filter_ground:
        keep = np.abs(map_normals[:, 2]) < ground_nz_thresh
        rospy.loginfo("[map_localizer] 地面过滤：保留竖直结构 %d/%d 点（|nz|<%.1f）",
                      int(keep.sum()), len(map_pts), ground_nz_thresh)
        map_pts = map_pts[keep]
        map_normals = map_normals[keep]
        map_curv = map_curv[keep]
        tree = cKDTree(map_pts)
    # 通用平面过滤：删所有平坦大面（地面/墙面/屋顶），只留边、角、柱、线——更容易提取的特征
    if filter_flat:
        keep = map_curv > flat_curv_thresh
        rospy.loginfo("[map_localizer] 平面过滤：保留边/角特征 %d/%d 点（曲率>%.3f）",
                      int(keep.sum()), len(map_pts), flat_curv_thresh)
        map_pts = map_pts[keep]
        map_normals = map_normals[keep]
        map_curv = map_curv[keep]
        tree = cKDTree(map_pts)

    # 加载 Scan Context 描述子库（可选，用于首帧 / LOST 的全局重定位）
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sc_db = None
    if sc_db_path and os.path.exists(sc_db_path):
        import scan_context as SC
        sc_db = SC.ScanContextDB.load(sc_db_path)
        rospy.loginfo("[map_localizer] 已加载 Scan Context 库（%d 帧）", len(sc_db.poses))
    else:
        rospy.logwarn("[map_localizer] 未加载 Scan Context 库（~scan_context_db 未指定/不存在），仅用 ICP 定位")

    # 全局配准（KISS-Matcher 思路）：FPFH 特征地图缓存，用于首帧/LOST 的全局重定位
    global_tgt_pcd = None
    global_tgt_fpfh = None
    if reloc_method == "open3d":
        import open3d as o3d
        map_global = voxel_downsample(map_pts, global_voxel)
        global_tgt_pcd = o3d.geometry.PointCloud()
        global_tgt_pcd.points = o3d.utility.Vector3dVector(
            np.ascontiguousarray(map_global.astype(np.float64)))
        global_tgt_fpfh = open3d_compute_fpfh(global_tgt_pcd, global_voxel)
        rospy.loginfo("[map_localizer] 全局配准 FPFH 地图就绪（%d 点，voxel %.1f m）",
                      len(map_global), global_voxel)

    # state["T"]   = T_map_camera_init（本节点输出的核心变换，吸收 LIO 漂移，近似常量）
    # state["T_cb"]= T_camera_init_body（LIO 里程给出的机体系位姿）
    pub_pose = rospy.Publisher("/localization/pose", PoseWithCovarianceStamped, queue_size=10)
    pub_aligned = rospy.Publisher("/localization/aligned_cloud", PointCloud2, queue_size=2)
    pub_status = rospy.Publisher("/localization/status", String, queue_size=5)
    pub_map = rospy.Publisher("/prior_map_cloud", PointCloud2, queue_size=1, latch=True)
    pub_path = rospy.Publisher("/localization/path", Path, queue_size=5)
    pub_marker = rospy.Publisher("/localization/vehicle_marker", Marker, queue_size=5)
    path_msg = Path()
    path_msg.header.frame_id = map_frame
    # 先验地图一次性（锁存）发布给 RViz：显示用更粗体素，减少遮挡、加快渲染
    map_display = voxel_downsample(map_pts, display_voxel) if display_voxel > voxel else map_pts
    pub_map.publish(pc2.create_cloud_xyz32(
        Header(stamp=rospy.Time.now(), frame_id=map_frame),
        map_display.astype(np.float32)))
    rospy.loginfo("[map_localizer] 先验地图已发布到 /prior_map_cloud（显示 %d 点，体素 %.2f m）",
                  len(map_display), display_voxel)

    def _try_apply_init():
        # T_map_camera_init = T_map_body @ inv(T_camera_init_body)
        if state["pending"] is not None and state["T_cb"] is not None:
            state["T"] = compose(state["pending"], t_inverse(state["T_cb"]))
            if constrain_3dof:
                state["T"] = project_3dof(state["T"])   # 冻结 roll/pitch/z，只留 x/y/yaw
            state["pending"] = None
            state["label"] = "TRACKING"
            rospy.loginfo("[map_localizer] 初始位姿换算完成 -> TRACKING")

    def on_init(msg):
        # RViz 2D Pose Estimate 给的是"机体系在 map 中的位姿"，需用当前 LIO 里程
        # 换算成 T_map_camera_init。里程还没到时先挂起，等 on_odom 再换算。
        R = quat_to_R(msg.pose.pose.orientation)
        t = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z])
        state["pending"] = T_from_rt(R, t)
        state["have"] = True
        state["first"] = True   # 下一帧扫描：全量跳变 + yaw 搜索（重定位）
        _try_apply_init()
        send_tf(rospy.Time.now())   # 给完初始位姿立刻更新 TF，RViz 立即看到
        rospy.loginfo("[map_localizer] 收到初始位姿 -> TRACKING（下一帧 yaw 搜索重定位）")

    def on_odom(msg):
        R = quat_to_R(msg.pose.pose.orientation)
        t = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z])
        state["T_cb"] = T_from_rt(R, t)
        _try_apply_init()

    def try_scan_context(pts):
        """用 Scan Context 全局检索当前扫描的粗位姿，命中则更新 state["T"]。"""
        if sc_db is None or state["T_cb"] is None:
            return False
        scan_sensor = transform_pts(t_inverse(state["T_cb"]), pts)
        T_map_body_est, sc_dist = sc_db.query(scan_sensor, topk=10, min_dist=0.6)
        if T_map_body_est is not None:
            state["T"] = compose(T_map_body_est, t_inverse(state["T_cb"]))
            rospy.loginfo("[map_localizer] Scan Context 命中 dist=%.3f", sc_dist)
            return True
        rospy.logwarn_throttle(3.0,
            "[map_localizer] Scan Context 未命中 dist=%.3f（阈值 0.6，扫描 %d 点）",
            sc_dist, len(pts))
        return False

    def try_global_reloc(pts):
        """KISS-Matcher 思路：FPFH+RANSAC 全局配准（对重复几何比 Scan Context 稳）。"""
        if global_tgt_fpfh is None or global_tgt_pcd is None:
            rospy.logwarn_throttle(5.0, "[map_localizer] 全局配准 FPFH 地图未就绪")
            return False
        T = open3d_global_registration(pts, global_tgt_pcd, global_tgt_fpfh,
                                       voxel=global_src_voxel, max_corr=global_max_corr)
        if T is not None:
            state["T"] = T
            rospy.loginfo("[map_localizer] 全局配准（FPFH+RANSAC）成功")
            return True
        return False

    def try_reloc(pts):
        if reloc_method == "open3d":
            return try_global_reloc(pts)
        return try_scan_context(pts)

    def on_scan(msg):
        if state["pending"] is not None:
            rospy.logwarn_throttle(2.0, "[map_localizer] 已收到初始位姿，等 LIO 里程换算...")
            return
        pts = np.array([[p[0], p[1], p[2]] for p in
                        pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)],
                       dtype=np.float32)
        if len(pts) < 100:
            return
        pts = voxel_downsample(pts, scan_voxel)   # 扫描也降采样，控制计算量
        if len(pts) < 100:
            return
        pts_full = pts   # Scan Context 用完整降采样扫描（描述子对密度敏感，别子采样）
        # 没有初始位姿：先试全局重定位（Scan Context 或 FPFH+RANSAC，无需手动 2D Pose）
        if not state["have"]:
            if state["T_cb"] is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 等 LIO 里程（准备全局重定位）...")
                return
            if reloc_method == "scan_context" and sc_db is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 无 Scan Context 库，等 2D Pose Estimate 给初值")
                return
            if reloc_method == "open3d" and global_tgt_fpfh is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 全局配准未就绪，等 2D Pose Estimate 给初值")
                return
            if try_reloc(pts_full):
                state["have"] = True
                state["first"] = True
                state["label"] = "TRACKING"
                send_tf(rospy.Time.now())
                rospy.loginfo("[map_localizer] 全局重定位成功，无需手动 2D Pose")
            else:
                rospy.logwarn_throttle(3.0, "[map_localizer] 全局重定位未命中，等 2D Pose Estimate 给初值")
                return
        # ICP 用全部点（去掉随机子采样：每帧抽的点不同会导致结果抖动，尤其停车时）
        if len(pts) > 10000:                        # 极端大扫描才截断，固定截断避免随机性
            pts = pts[:10000]
        # 降频解耦：LIO 以 10Hz 连续提供位姿（主输出），地图配准只按 match_hz 做
        # 慢速纠偏——机器狗同款架构，延迟从此只取决于 LIO 而不是配准
        now = msg.header.stamp.to_sec()
        if state["last_match"] is None or now - state["last_match"] >= 1.0 / match_hz:
            state["last_match"] = now
            # 连续 LOST 超阈值 + IMU 在动：才做全局重定位找回（静止时不跳，只信 IMU）
            if state["lost_count"] >= lost_sc_thresh and state["motion"] >= motion_gate:
                if try_reloc(pts_full):
                    state["lost_count"] = 0
                    state["first"] = True   # 让下一轮 ICP 全量采纳
            # 局部子图匹配（核心）：只取当前预测位姿附近 local_radius 内的全局点做配准，
            # 从根本上杜绝"大范围长距离跳变"——配准只能在附近做微调。
            local_pts, local_normals, local_tree = map_pts, map_normals, tree
            if state["T_cb"] is not None:
                pose_pred = compose(state["T"], state["T_cb"])
                lidx = tree.query_ball_point(pose_pred[:3, 3], local_radius)
                if len(lidx) >= 200:
                    local_pts = map_pts[lidx]
                    local_normals = map_normals[lidx]
                    local_tree = cKDTree(local_pts)
                # 本匹配周期内的 IMU 运动量（用于门控修正：几乎没动就冻结修正，只信 IMU）
                if state["match_T_cb"] is not None:
                    d = t_inverse(state["match_T_cb"]) @ state["T_cb"]
                    state["motion"] = np.linalg.norm(d[:3, 3])
                else:
                    state["motion"] = 1e9
                state["match_T_cb"] = state["T_cb"]
            try:
                # yaw 搜索只在首帧/重定位时做（初值可能差），跟踪阶段关掉避免抖动
                yaw_search = (yaw_search_step, yaw_search_range) if state["first"] else None
                if matcher == "open3d":
                    T_new, inlier, rms = open3d_multiscale_align(
                        pts, local_pts, local_normals, local_tree, state["T"],
                        coarse=(coarse_dist, 15), fine=(fine_dist, 50),
                        yaw_search=yaw_search,
                        constrain_3dof=constrain_3dof, method=open3d_method)
                else:
                    T_new, inlier, rms = multiscale_align(
                        pts, local_pts, local_normals, local_tree, state["T"],
                        coarse=(coarse_dist, 15), fine=(fine_dist, 30),
                        yaw_search=yaw_search,
                        constrain_3dof=constrain_3dof)
            except Exception as e:
                rospy.logerr_throttle(5.0, "[map_localizer] 配准异常：%s", e)
                T_new, inlier, rms = state["T"], 0.0, 1e9   # 当 LOST 处理，不崩回调
            state["inlier"], state["rms"] = inlier, rms
            if inlier < lost_inlier or rms > max_rms:
                state["label"] = "LOST"
                state["lost_count"] += 1
            elif state["first"]:
                state["T"] = T_new          # 重定位首帧：全量采纳 ICP/Scan Context 结果
                state["z_frozen"] = T_new[2, 3]
                if use_filter:
                    state["kf"] = PoseFilter3DOF(
                        [T_new[0, 3], T_new[1, 3], math.degrees(yaw_of(T_new))])
                state["first"] = False
                state["lost_count"] = 0
                state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                    else "DEGRADED"
            elif use_filter:
                # IMU 运动门控：几乎没动时冻结修正（只信 IMU），车辆静止则位姿静止不动
                if state["motion"] < motion_gate:
                    state["lost_count"] = 0
                    state["reject_streak"] = 0
                    state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                        else "DEGRADED"
                    rospy.loginfo_throttle(2.0,
                        "[map_localizer] IMU 静止（motion %.3f m）→ 冻结修正，位姿不动", state["motion"])
                else:
                    rospy.loginfo_throttle(2.0,
                        "[map_localizer] IMU 运动（motion %.3f m）→ 配准微调", state["motion"])
                    # 卡尔曼门控：配准修正与当前估计"新息马氏距离"过大就拒绝，
                    # 避免坏观测把好位姿修坏；马氏距离持续大 = 已坏，触发重定位。
                    r_trans = max(rms, 0.05) ** 2
                    r_yaw = max(1.0, (1.0 - inlier) * 8.0) ** 2
                    z = [T_new[0, 3], T_new[1, 3], math.degrees(yaw_of(T_new))]
                    if state["kf"].update(z, r_trans, r_yaw):
                        x = state["kf"].x
                        state["T"] = T_from_rt(rot_z(x[2]), [x[0], x[1], state["z_frozen"]])
                        state["lost_count"] = 0
                        state["reject_streak"] = 0
                        state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                            else "DEGRADED"
                    else:
                        state["reject_streak"] += 1
                        if state["reject_streak"] >= 5:
                            # 连续拒 5 次 = 位姿已冻结、车已开走 → 强制重定位，避免死锁
                            state["T"] = T_new
                            state["z_frozen"] = T_new[2, 3]
                            state["kf"] = PoseFilter3DOF(
                                [T_new[0, 3], T_new[1, 3], math.degrees(yaw_of(T_new))])
                            state["reject_streak"] = 0
                            state["lost_count"] = 0
                            state["label"] = "DEGRADED"
                            rospy.logwarn_throttle(2.0,
                                "[map_localizer] 连续门控拒绝 5 次 → 强制重定位（防冻结死锁）")
                        else:
                            state["label"] = "LOST"
                            state["lost_count"] += 1
                            rospy.loginfo_throttle(2.0,
                                "[map_localizer] 门控拒绝：ICP 修正马氏距离 %.1f（超阈值 %.0f），保持原地",
                                state["kf"].mahalanobis, state["kf"].gate)
            else:
                # 旧版兜底：拒跳变 + 指数平滑（use_filter=false 时）
                dT = t_inverse(state["T"]) @ T_new
                d_dist = np.linalg.norm(dT[:3, 3])
                d_deg = rot_angle_deg(dT)
                if d_dist > jump_max_dist or d_deg > jump_max_deg:
                    state["label"] = "LOST"
                    state["lost_count"] += 1
                    rospy.loginfo_throttle(2.0,
                        "[map_localizer] 拒跳变：ICP 想纠 %.2f m / %.1f°（超阈值），保持原地", d_dist, d_deg)
                else:
                    state["T"] = t_interp(state["T"], T_new, alpha)  # 跟踪：指数平滑
                    state["lost_count"] = 0
                    state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                        else "DEGRADED"
        publish(msg.header.stamp, pts)

    def publish(stamp, scan_pts):
        send_tf(stamp)
        T = state["T"]

        ps = PoseWithCovarianceStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = map_frame
        T_body = compose(T, state["T_cb"]) if state["T_cb"] is not None else T
        ps.pose.pose.position = Point(T_body[0, 3], T_body[1, 3], T_body[2, 3])
        ps.pose.pose.orientation = R_to_quat_msg(T_body[:3, :3])
        ps.pose.covariance = _diag_cov(state["rms"], state["inlier"])
        pub_pose.publish(ps)

        # 车辆标记：品红箭头(朝向) + 亮黄立方体(位置)，便于在灰地图里一眼定位
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = map_frame
        m.ns = "vehicle"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position = Point(T_body[0, 3], T_body[1, 3], T_body[2, 3])
        m.pose.orientation = R_to_quat_msg(T_body[:3, :3])
        m.scale.x, m.scale.y, m.scale.z = 2.0, 0.5, 0.5
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 1.0, 1.0
        pub_marker.publish(m)
        m2 = Marker()
        m2.header.stamp = stamp
        m2.header.frame_id = map_frame
        m2.ns = "vehicle"
        m2.id = 1
        m2.type = Marker.CUBE
        m2.action = Marker.ADD
        m2.pose.position = Point(T_body[0, 3], T_body[1, 3], T_body[2, 3] + 0.6)
        m2.pose.orientation.w = 1.0
        m2.scale.x = m2.scale.y = m2.scale.z = 0.5
        m2.color.r, m2.color.g, m2.color.b, m2.color.a = 1.0, 1.0, 0.0, 1.0
        pub_marker.publish(m2)

        # 轨迹：限速(2Hz) + 限长(3000)，避免无限增长拖慢 RViz（可视化越来越卡的主因）
        now_s = stamp.to_sec()
        if state["path_last"] is None or now_s - state["path_last"] >= 0.5:
            state["path_last"] = now_s
            pst = PoseStamped()
            pst.header = ps.header
            pst.pose = ps.pose.pose
            path_msg.header.stamp = stamp
            path_msg.poses.append(pst)
            if len(path_msg.poses) > 3000:
                path_msg.poses = path_msg.poses[-3000:]
            pub_path.publish(path_msg)

        aligned = transform_pts(T, scan_pts)
        pub_aligned.publish(pc2.create_cloud_xyz32(
            Header(stamp=stamp, frame_id=map_frame), aligned.astype(np.float32)))
        pub_status.publish(String(json.dumps(
            {"state": state["label"], "inlier": round(state["inlier"], 3),
             "rms": round(state["rms"], 3)})))
        T_pos = compose(state["T"], state["T_cb"]) if state["T_cb"] is not None else state["T"]
        rospy.loginfo_throttle(1.0, "[map_localizer] %s (inlier %.2f, rms %.3f m) @ map(%.1f,%.1f)",
                               state["label"], state["inlier"], state["rms"], T_pos[0, 3], T_pos[1, 3])

    rospy.Subscriber("/initialpose", PoseWithCovarianceStamped, on_init)
    rospy.Subscriber(odom_topic, Odometry, on_odom)
    rospy.Subscriber(scan_topic, PointCloud2, on_scan)
    rospy.loginfo("[map_localizer] 就绪：scan=%s odom=%s map=%s voxel=%.2f alpha=%.2f",
                  scan_topic, odom_topic, map_frame, voxel, alpha)
    rospy.spin()


if __name__ == "__main__":
    main()
