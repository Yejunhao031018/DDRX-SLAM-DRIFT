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
import time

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


def estimate_features(points, k=10, chunk=200000):
    """返回 (法向, 曲率)。曲率 = 最小特征值/特征值之和：平面≈0，边/角/柱大。

    批量向量化：原实现逐点 `np.linalg.eigh(np.cov(...))`，58 万点地图约 13s；
    这里把邻域堆成 (N,k,3) 一次批量求特征值，按 chunk 分块控制内存。
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0)
    k = min(n, max(3, int(k)))
    tree = cKDTree(points)
    normals = np.zeros_like(points)
    curv = np.zeros(n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        p = points[start:end]
        _, idx = tree.query(p, k=k)
        if idx.ndim == 1:
            idx = idx[:, None]
        neigh = points[idx]                              # (m, k, 3)
        centered = neigh - neigh.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered) / float(k)
        eva, evc = np.linalg.eigh(cov)                   # 升序
        nn = evc[:, :, 0].copy()
        flip = np.einsum("ni,ni->n", nn, p) > 0
        nn[flip] *= -1
        normals[start:end] = nn
        s = eva.sum(axis=1)
        curv[start:end] = np.where(s > 1e-12, eva[:, 0] / s, 0.0)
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
    """最小二乘刚体配准：求把 src 变换到 dst 的 (R,t)。

    注意：H = (dst-μd)ᵀ(src-μs) = Σᵀ，正确旋转是 R = U Vᵀ；
    旧实现写成 R = V Uᵀ（转置），在非小角度下会把粗配准转反。
    """
    mu_s, mu_d = src.mean(0), dst.mean(0)
    H = (dst - mu_d).T @ (src - mu_s)
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = U @ Vt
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
        J = np.zeros((len(p), 6))
        # 左乘扰动 R' = exp([δ]×) R 时，∂(n·p)/∂δ = p × n（用变换后的 p，不是源点 ps）
        J[:, :3] = np.cross(p, n)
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


def _yaw_deg(T):
    return math.degrees(yaw_of(T))


def _roll_pitch_deg(T):
    """从旋转矩阵取 roll/pitch（deg），用于判断 LIO 姿态是否已经崩了。"""
    r = T[:3, :3]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))
    roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return roll, pitch


def odom_sanity(T_cb, abs_z, max_rp_deg):
    """LIO 里程合理性检查。T_cb = T_camera_init_body（LIO 世界系里的机体系位姿）。

    动机：LIO 在长期无绝对参考时会慢慢发散（实测 z 漂到 -298m / -667884m，
    roll/pitch 漂到 20°/29°）。这种时候地图配准注定失败，继续尝试只会空耗 CPU、
    并把"定位层坏了"的结论误扣在配准头上。

    返回 (ok, reason, z_suspect)。语义分层（实测依据）：
      - roll/pitch 越界 = 硬失败（ok=False）。姿态崩了，T×T_cb 的水平投影也崩，
        配准没有任何意义。
      - z 越界 = 软警告（z_suspect=True，但 ok 仍为 True）。3-DOF 定位里 xy/yaw
        只依赖 T_cb 的 xy 分量，z 完全不参与配准（plane/ground 模式还会直接把它
        覆盖掉）。实测 loc_robust.bag：LIO z 已漂到 -60m 时，xy 定位误差仍是 0.06m。
        所以 z 只用于提示"LIO 不可信"，不该阻止配准——否则会把好段白白判死。

    阈值：roll/pitch 35°（车顶雷达正常起停到 15~17°，本仓库地图实测），
    z 60m（室外路线不该到几十米，且实测该 bag 的 z 漂移约 -0.09 m/m 航程）。
    """
    if T_cb is None:
        return False, "no_odom", False
    z = float(T_cb[2, 3])
    roll, pitch = _roll_pitch_deg(T_cb)
    if abs(roll) > max_rp_deg or abs(pitch) > max_rp_deg:
        return False, "odom_rp=%.0f/%.0f>%.0f" % (roll, pitch, max_rp_deg), False
    if abs(z) > abs_z:
        return True, "odom_z=%.1f>%.0f" % (z, abs_z), True
    return True, "", False


def _cands_agree(Ts, max_dist, max_deg):
    """一组候选位姿是否两两一致（用于首帧重定位的连续确认）。"""
    if len(Ts) < 2:
        return True
    xs = np.array([T[0, 3] for T in Ts])
    ys = np.array([T[1, 3] for T in Ts])
    if xs.max() - xs.min() > max_dist or ys.max() - ys.min() > max_dist:
        return False
    yaws = np.array([_yaw_deg(T) for T in Ts])
    ref = yaws[0]
    diff = (yaws - ref + 180.0) % 360.0 - 180.0
    return float(np.max(np.abs(diff))) <= max_deg


def _jump_of(T_old, T_new):
    """返回 (dxy, dyaw_deg)：新位姿相对旧位姿的水平平移(m) 与航向差(度)。

    注意 rot_angle_deg() 返回的就是「度」，不要再套 math.degrees()
    （套了等于把 60° 阈值压成 1.05°，任何 >1° 的合法修正都会被拒）。
    自动重定位的"跳太远"判定只看 xy+yaw：3-DOF 约束下 z 不是配准自由度，
    用 3D 距离会把 LIO 的 z 抖动误判成跳变。"""
    dxy = float(np.linalg.norm(np.asarray(T_new)[:2, 3] - np.asarray(T_old)[:2, 3]))
    dyaw = rot_angle_deg(t_inverse(T_old) @ T_new)
    return dxy, float(dyaw)


def _median_pose(Ts):
    """取一组位姿的中位（x/y 中位数、yaw 圆均值、z 取第一个）。"""
    xs = np.array([T[0, 3] for T in Ts])
    ys = np.array([T[1, 3] for T in Ts])
    yaws = np.radians([_yaw_deg(T) for T in Ts])
    yaw = math.degrees(float(np.angle(np.mean(np.exp(1j * yaws)))))
    return T_from_rt(rot_z(yaw), [float(np.median(xs)), float(np.median(ys)), Ts[0][2, 3]])


class GroundGrid(object):
    """地图地面高度网格：按 (x,y) 查局部地面 z。

    用途：把输出 z 锁在 "局部地面 z + 雷达对地高度"，而不是冻结在初始值。
    地图里水平法向(|nz|>=nz_thresh)的点视为地面/屋顶；每个格子取低分位 z
    （避开屋顶和低噪点）；查询时格子为空就向邻域扩，最后回退到全局中位。

    v4 地图：地面峰值约 -1.27m，起点传感器 z≈0 → 雷达对地高度自动约 1.27m；
    轨迹 z 从 0 爬到 5.43m（路线有起伏），所以 z 必须跟着地面走，不能冻结。
    """

    def __init__(self, pts, normals, res=1.0, nz=0.7, percentile=5.0, margin=5.0):
        self.res = float(max(res, 0.1))
        mask = np.abs(normals[:, 2]) >= nz
        g = pts[mask]
        x0 = float(pts[:, 0].min() - margin)
        y0 = float(pts[:, 1].min() - margin)
        x1 = float(pts[:, 0].max() + margin)
        y1 = float(pts[:, 1].max() + margin)
        self.x0, self.y0 = x0, y0
        self.nx = int(math.ceil((x1 - x0) / self.res)) + 1
        self.ny = int(math.ceil((y1 - y0) / self.res)) + 1
        grid = np.full((self.nx, self.ny), np.nan)
        if len(g) >= 3:
            ix = np.floor((g[:, 0] - x0) / self.res).astype(np.int64)
            iy = np.floor((g[:, 1] - y0) / self.res).astype(np.int64)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            ix, iy, gz = ix[ok], iy[ok], g[ok, 2]
            keys = ix * self.ny + iy
            order = np.argsort(keys, kind="mergesort")
            ks, zs = keys[order], gz[order]
            uniq, start, counts = np.unique(ks, return_index=True, return_counts=True)
            for k, s, c in zip(uniq, start, counts):
                if c >= 3:
                    grid[int(k) // self.ny, int(k) % self.ny] = np.percentile(
                        zs[s:s + c], percentile)
        self.grid = grid
        self.n_cells = int(np.isfinite(grid).sum())
        finite = grid[np.isfinite(grid)]
        self.default = float(np.median(finite)) if len(finite) else 0.0
        self.z_low = float(np.percentile(finite, 2)) if len(finite) else 0.0
        # 地面网格的高低位差：z 自洽的地图这条应该只有几米（v4 实测 ~4.5m，路线有起伏）；
        # 若差出几十上百米，说明先验地图自身的 z 已随航程漂走（实测 loc_robust 图
        # 地面从 −5m 漂到 −300m，spread≈240m），此时"局部地面"毫无意义。
        self.z_spread = (float(np.percentile(finite, 98) - np.percentile(finite, 2))
                         if len(finite) else 0.0)

    def z_at(self, x, y, max_rad=4):
        ix = int(math.floor((x - self.x0) / self.res))
        iy = int(math.floor((y - self.y0) / self.res))
        for rad in (0, 1, 2, max_rad):
            xa, xb = max(0, ix - rad), min(self.nx, ix + rad + 1)
            ya, yb = max(0, iy - rad), min(self.ny, iy + rad + 1)
            if xa >= xb or ya >= yb:
                continue
            sub = self.grid[xa:xb, ya:yb]
            vals = sub[np.isfinite(sub)]
            if len(vals):
                return float(np.median(vals))
        return self.default


def _lock_T_z(T, T_cb, ground, sensor_height):
    """ground 模式：T_z = 局部地面 z + 雷达高度 - T_cb.z，机体系 z = 地面 + 高度。"""
    if ground is None or T_cb is None:
        return T
    body = compose(T, T_cb)
    gz = ground.z_at(body[0, 3], body[1, 3])
    T = T.copy()
    T[2, 3] = gz + sensor_height - T_cb[2, 3]
    return T


def _apply_z(T, T_cb, z_frozen, ground, sensor_height, z_mode, map_sensor_z, plane_z,
             refine_z_max=None):
    """按 z_mode 设置 T_map_camera_init 的 z。

    anchor（默认）：只定一次 T_z（首次初始化时 = map_sensor_z - T_cb.z），
        之后跟踪/重定位都保持这个 T_z；2D Pose 的 z 永远不参与。
    refine：anchor 的升级版 —— T_z 仍以 anchor 偏置为基准，但允许配准算出的 z
        在 ±refine_z_max 内修正它（相当于"锁偏置 + 小范围自校正"）。
        实测（a5_z_fix.py，92 帧）把精配放开 z 后 base>0.12 从 21% 降到 7%，
        因为 T_map_cinit 的真实 z 有 ±0.8 m 抖动，锁死会留下残差。
        用法：on_scan 里配准前给 state 打上 state["z_refined"]（配准算出的 T_z），
        本函数只采纳与 anchor 偏置相差 ≤ refine_z_max 的修正。
    plane：平面场景。每帧令 T_z = plane_z - T_cb.z，使机体系 z 恒等于 plane_z，
        完全屏蔽 LIO 的 z 漂移（车在平地上，高度不变）。
        注意：漂图上 T_cb.z 可漂到 -286 m，会让 T_z=-T_cb.z 被推到几百米外，
        导致 xy 配准一起崩（§17.8）——漂图请用 anchor/refine，不要用 plane。
    ground：T_z = 局部地面 z + 雷达对地高度 - T_cb.z（随地形起伏）。
    返回 (T, z_frozen)。
    """
    if z_mode == "refine":
        if z_frozen is None and T_cb is not None:
            z_frozen = float(map_sensor_z - T_cb[2, 3])
        if z_frozen is not None:
            T = T.copy()
            zr = T[2, 3]
            if refine_z_max is not None and abs(zr - z_frozen) <= refine_z_max:
                T[2, 3] = zr            # 采纳配准的 z 修正（在容差内）
            else:
                T[2, 3] = float(z_frozen)   # 超出容差：不信配准，回落到锚定偏置
        return T, z_frozen
    if z_mode == "ground":
        T2 = _lock_T_z(T, T_cb, ground, sensor_height)
        return T2, float(T2[2, 3])
    if z_mode == "plane":
        if T_cb is None:
            return T, z_frozen
        T = T.copy()
        T[2, 3] = float(plane_z) - T_cb[2, 3]
        return T, float(T[2, 3])
    # anchor
    if z_frozen is None and T_cb is not None:
        z_frozen = float(map_sensor_z - T_cb[2, 3])
    if z_frozen is not None:
        T = T.copy()
        T[2, 3] = float(z_frozen)
    return T, z_frozen





class PoseFilter3DOF(object):
    """3 自由度 (x, y, yaw) 卡尔曼滤波，门控配准修正。

    状态 = 配准修正量（T_map_camera_init 的 x/y/yaw），随机游走（吸收 LIO 漂移）。
    用"新息马氏距离"做门控：ICP 提出的修正与当前估计差太远就拒绝（避免"把好的修坏"），
    同时马氏距离本身也是健康度指标（持续偏大 = 已坏，触发重定位）。

    q_trans 必须与"LIO 漂移速率"匹配，不能取 1e-4 这种纯数值防零。
    稳态增益 K≈q/(q+r)（r=rms²≈0.02），滞后 = 每周期漂移步长 / K：
      q=1e-4 → K=0.064 → 车速 10m/s、配准 2Hz（0.05m/周期）时滞后 0.78m，
                超过门控 3σ 门限（≈0.42m）→ 每帧都被拒 → 误判丢失/误触发重定位。
      q=2e-3 → K=0.257 → 滞后 0.19m，门控仍能拦住米级伪解（那是 3~5 m）。
    实测（drift randomwalk/smooth 各 300 帧）：q=1e-4 时门控反复拒绝，
    300 帧只剩 260 帧、末段残差 5.76m；调大后门控几乎不再误拒。
    """
    def __init__(self, x0, q_trans=2e-3, q_yaw=5e-2, gate=9.0):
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

    def soften(self, factor=4.0, p_max=1.0):
        """门控拒绝后放大过程不确定度（有上限），让下一帧的 3σ 门限变宽。

        这是标准的自适应 KF 处理：单次拒绝说明"模型预测在这一帧不可靠"，
        但它本身不足以判定"观测坏"。连续拒绝时如果不放宽门限，滤波器会一直
        滞后于 LIO 漂移，永远追不上。

        上限 p_max 很关键：3σ 门限 ≈ 3·sqrt(P+R)，把 P 限制在 1.0 量级可让
        门限放宽到 ~3m，正好覆盖 LIO 的真实漂移量级，同时仍能拦住米级伪解
        （实测自相似走廊里 ±5m 重定位窗会锁到 y 偏 8.7m 的伪极小）。"""
        self.P = self.P * float(factor)
        lim = float(p_max)
        if lim > 0.0:
            for i in range(self.P.shape[0]):
                self.P[i, i] = min(self.P[i, i], lim)


def _inlier_ratio(src, tree, T, dist):
    d, _ = tree.query(transform_pts(T, src))
    return float((d < dist).mean())


def _kdtree_query(tree, pts, workers=-1, gate=None):
    """cKDTree.query 的跨版本并行封装；给了 gate 就带上界，远点立刻返回 inf。

    scipy>=1.6 用 workers=-1，1.2~1.5 用 n_jobs=-1，更早版本（车机 0.19.1）
    只能串行回退——回退不改结果，只影响耗时。

    **关键（实测 2026-12-08）**：级 1 的候选点大多落在离地图很远的位置，普通
    query 无法提前剪枝（24300 个远点 0.35s）。加 distance_upper_bound=gate 后
    远点直接判 inf（0.002s），1.17M 点从 15.8s 降到 0.5s 量级。因为最终判定
    本来就是 d < gate，加上界**完全不改结果**。
    """
    kw = {} if gate is None else {"distance_upper_bound": gate}
    if workers:
        for name in ("workers", "n_jobs"):
            try:
                return tree.query(pts, k=1, **dict(kw, **{name: workers}))
            except TypeError:
                continue
    return tree.query(pts, k=1, **kw)


def vec_inlier(P, offs, tree, gate, workers=-1):
    """向量化内点率：P (N,3) 基准点，offs (K,3) 平移候选，返回 (K,)。

    一次性把 K×N 个点送进 KDTree。大窗粗搜（48 航向 × 405 偏移 × 100 点
    ≈ 1.9M 次查询）在串行下要 25 s，带 distance_upper_bound 上界后降到秒级。
    """
    K, N = len(offs), len(P)
    p = (P[None, :, :] + offs[:, None, :]).reshape(-1, 3)
    d, _ = _kdtree_query(tree, p, workers, gate)
    return (d < gate).reshape(K, N).mean(1)


def hierarchical_reloc(pts, tree, anchor_pos, t_cb, r_cb=None,
                       xy_r=10.0, xy_step=2.5, z_r=2.0, z_step=1.0,
                       yaw_step=7.5, n_coarse=100, gate1=0.5, gate2=0.4,
                       xy_step3=0.2, z_step3=0.1, yaw_step3=0.5, n_coarse3=300,
                       workers=-1, log=None):
    """向量化三级（yaw → 平移 → 细化）全局重定位，返回 (T, inlier)。

    为什么不能沿用旧路线（SC 位姿直接当初值 + 小窗相关匹配）：
      Scan Context 的位置可靠但**航向不可靠**（列移位量化 + 自相似，实测偏
      28°），且 anchor 本身有系统性偏移（map_1119_yjh_v4 实测 7.79 m，
      top-20 候选全部偏 7~11 m）。把 SC 位姿当 T0 再扰动 (dx,dy,dyaw) 时，
      航向误差会与平移耦合——绕错误中心转 30° 会把 100 m 外的点甩到 50 m
      外，窗口怎么放大都够不着。实测把相关匹配窗口从 ±5 m/±15° 放大到
      ±10 m/±180° 仍是全失败（inlier 0.01~0.18）。

    正确做法（实测得出，别改）：**先定航向，再定平移**。对每个候选航向
    yaw，平移由 t = anchor − R·t_cb 直接解出（保证机体系正好落在 anchor），
    再叠加一个平移偏移网格吸收 anchor 的系统性偏移。

      R_T = Rz(yaw) · R_cb^T      （R_cb = LIO 机体系姿态）
      t_T = anchor − R_T · t_cb  + off

    三级：级1 yaw 全 360° / step，xy ±xy_r / xy_step，z ±z_r / z_step
          （粗到能覆盖 anchor 偏移）；级2 yaw ±step / step·0.2，xy ±2.5/0.5；
          级3 yaw ±1.5/yaw_step3，xy ±0.5/xy_step3，扫描降采样到 n_coarse3 点
          （级3 只负责把种子送进点对面收敛盆地，精度由后续 multiscale_refine 决定）。
    """
    R_cb = np.eye(3) if r_cb is None else np.asarray(r_cb, float)
    R_cb_T = R_cb.T
    p_anchor = np.asarray(anchor_pos, dtype=float)
    t_cb = np.zeros(3) if t_cb is None else np.asarray(t_cb, dtype=float)

    p1 = pts
    if len(p1) > n_coarse:
        step = max(1, len(p1) // n_coarse)
        p1 = p1[::step][:n_coarse]

    # ---- 级 1：航向全周 + 大平移窗 ----
    xy1 = np.arange(-xy_r, xy_r + 1e-9, xy_step)
    dz1 = np.arange(-z_r, z_r + 1e-9, z_step)
    offs1 = np.array([[dx, dy, dz] for dx in xy1 for dy in xy1 for dz in dz1])
    best = None
    for yd in np.arange(0.0, 360.0, yaw_step):
        R_T = rot_z(yd) @ R_cb_T
        t_T = p_anchor - R_T @ t_cb
        P = (R_T @ p1.T).T + t_T
        inl = vec_inlier(P, offs1, tree, gate1, workers)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), offs1[k].copy())
    a1, yd1, o1 = best
    if log:
        log("级1 inl=%.3f yaw=%.1f off=(%+.1f,%+.1f,%+.1f)" % (a1, yd1, o1[0], o1[1], o1[2]))

    # ---- 级 2：航线邻域 + 中窗 ----
    xy2 = np.arange(-2.5, 2.5 + 1e-9, 0.5)
    dz2 = np.arange(-1.0, 1.0 + 1e-9, 0.25)
    offs2 = np.array([[dx, dy, dz] for dx in xy2 for dy in xy2 for dz in dz2])
    best = None
    for yd in np.arange(yd1 - yaw_step, yd1 + yaw_step + 1e-9, yaw_step / 5.0):
        R_T = rot_z(yd) @ R_cb_T
        t_T = p_anchor - R_T @ t_cb
        P = (R_T @ p1.T).T + t_T
        inl = vec_inlier(P, o1 + offs2, tree, gate2, workers)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), o1 + offs2[k])
    a2, yd2, o2 = best
    if log:
        log("级2 inl=%.3f yaw=%.1f off=(%+.2f,%+.2f,%+.2f)" % (a2, yd2, o2[0], o2[1], o2[2]))

    # ---- 级 3：精细网格 + 降采样扫描（最终精配仍用全点） ----
    # 实测（车机串行 scipy 0.19）：全点 1292 + 0.1/0.05 网格要 7.2s；降到 300 点
    # + 0.2/0.1 网格只要 0.4s，最终精配 inl 0.993→0.994、err 均在 0.1m 内。
    xy3 = np.arange(-0.5, 0.5 + 1e-9, xy_step3)
    dz3 = np.arange(-0.25, 0.25 + 1e-9, z_step3)
    offs3 = np.array([[dx, dy, dz] for dx in xy3 for dy in xy3 for dz in dz3])
    p3 = pts
    if len(p3) > n_coarse3:
        step = max(1, len(p3) // n_coarse3)
        p3 = p3[::step][:n_coarse3]
    best = None
    for yd in np.arange(yd2 - 1.5, yd2 + 1.5 + 1e-9, yaw_step3):
        R_T = rot_z(yd) @ R_cb_T
        t_T = p_anchor - R_T @ t_cb
        P = (R_T @ p3.T).T + t_T
        inl = vec_inlier(P, o2 + offs3, tree, gate2, workers)
        k = int(np.argmax(inl))
        if best is None or inl[k] > best[0]:
            best = (float(inl[k]), float(yd), o2 + offs3[k])
    a3, yd3, o3 = best
    if log:
        log("级3 inl=%.3f yaw=%.1f off=(%+.2f,%+.2f,%+.2f)" % (a3, yd3, o3[0], o3[1], o3[2]))

    R_T = rot_z(yd3) @ R_cb_T
    t_T = p_anchor - R_T @ t_cb + o3
    return T_from_rt(R_T, t_T), a3


def multiscale_refine(T0, pts, map_pts, map_normals, tree, T0_inlier=None,
                      fine_dist=(1.5, 0.8, 0.4, 0.2), gate=0.4, iters=30,
                      dof=None):
    """多尺度点对面精配（从远到近逐级收紧距限），只接受变好的结果。

    点对面是局部优化器：初值差太远会滑到伪极小。粗解 inlier 只有 0.2 时
    硬跑精配会掉到 0.06（实测）；反过来粗解 0.99 时精配能把 1.7 m 的 z
    残差和 0.5 m 的 xy 残差都收敛干净。因此逐级比较、不改善就退回。
    """
    def _inl(T):
        d, _ = tree.query(transform_pts(T, pts))
        return float((d < gate).mean())

    T = T0
    inl0 = _inl(T0) if T0_inlier is None else float(T0_inlier)
    best = (inl0, T0, float("nan"))
    for md in fine_dist:
        T_try, inl_try, rms_try = point_to_plane(
            pts, map_pts, map_normals, tree, T, max_dist=md, iters=iters, dof=dof)
        inl_eval = _inl(T_try)
        if inl_eval > best[0]:
            best = (inl_eval, T_try, rms_try)
            T = T_try
    return best[1], best[0], best[2]


def coarse_align(src, map_pts, tree, T0, dist=1.0, yaw_search=None, constrain_3dof=False):
    """粗配准（点对点 Umeyama）。yaw_search=(step_deg, range_deg) 时在航向上搜索，
    解决"位置大致对、航向偏差大"的 RViz 2D Pose Estimate 重定位场景。
    constrain_3dof 时把结果投影到 (x, y, yaw)，冻结 roll/pitch/z。

    关键：Umeyama 是在最近邻对应上解的，平面/自相似场景可能给出比 T0 更差的解。
    因此每个候选都和"原始 T0/原始 yaw 候选"比内点率，只保留更好的，保证粗配准不会
    把好的初值改坏。
    返回 (inlier_ratio, T_coarse)。
    """
    def _proj(T):
        return project_3dof(T) if constrain_3dof else T

    def _umeyama_T(Tc):
        p = transform_pts(Tc, src)
        d, idx = tree.query(p)
        m = d < dist
        if m.sum() < 50:
            return None
        R, t = umeyama(src[m], map_pts[idx[m]])
        return _proj(T_from_rt(R, t))

    # 先给 T0 自身一个基线，任何候选必须优于它才会被采纳
    best = (_inlier_ratio(src, tree, T0, dist * 0.5), _proj(T0))
    if yaw_search is None:
        T = _umeyama_T(T0)
        if T is not None:
            s = _inlier_ratio(src, tree, T, dist * 0.5)
            if s > best[0]:
                best = (s, T)
        return best
    step_deg, range_deg = yaw_search
    y0_deg = math.degrees(yaw_of(T0))
    t0 = T0[:3, 3]
    for off in _sym_axis(range_deg, step_deg):
        Tc = T_from_rt(rot_z(y0_deg + off), t0)
        # 原始候选（只转 yaw）也参与比较，避免 Umeyama 反而变差
        s_raw = _inlier_ratio(src, tree, Tc, dist * 0.5)
        if s_raw > best[0]:
            best = (s_raw, Tc)
        T = _umeyama_T(Tc)
        if T is not None:
            s = _inlier_ratio(src, tree, T, dist * 0.5)
            if s > best[0]:
                best = (s, T)
    return best


def multiscale_align(src, map_pts, map_normals, tree, T0,
                     coarse=(1.0, 15), fine=(0.4, 30), yaw_search=None,
                     constrain_3dof=False):
    inl_c, Tcoarse = coarse_align(src, map_pts, tree, T0,
                                  dist=coarse[0], yaw_search=yaw_search,
                                  constrain_3dof=constrain_3dof)
    dof = (2, 3, 4) if constrain_3dof else None
    # 两级点对面：先在粗距离上收敛，再收紧。只做 fine 一级时，
    # 若粗配准还差 ~20°，0.4m 对应门限太紧，会直接掉进错误极小。
    T, _, _ = point_to_plane(src, map_pts, map_normals, tree, Tcoarse,
                             max_dist=coarse[0], iters=max(10, coarse[1]), dof=dof)
    T, inlier, rms = point_to_plane(src, map_pts, map_normals, tree, T,
                                    max_dist=fine[0], iters=fine[1], dof=dof)
    return T, inlier, rms


def _sym_axis(half_range, step):
    """对称搜索轴，保证 ±half_range 两端都覆盖。

    旧实现 np.arange(-r, r+1e-9, step) 在 r 不是 step 整数倍时会漏掉 +端
    （例如 ±5m / 1.5m 只到 +4m），搜索窗口天然偏向负方向。
    """
    if step <= 0:
        return np.array([0.0])
    n = int(math.ceil(half_range / step - 1e-9))
    return np.arange(-n, n + 1) * float(step)


def _sigma_eff(sigma, step_m):
    """打分核宽度与实际网格步长匹配。

    格子间距 h 时任意真值到最近格点的最坏距离是 h/√2（对角）。若 h >> sigma，
    真解所在格点的 exp(-d²/σ²) 接近 0（h=1.5/σ=0.5 时 ≈1e-4），搜索会跳到远处
    "碰巧压在格点上"的伪结构。

    实测（experiments/a5/a5_h_sigma_2d.py，recover 窗口 ±12 m、偏移 1 m、16 帧）：

        h=0.5 : σ=0.5 -> 12%，σ=0.75/1.0 -> 6%
        h=1.0 : σ=0.5/0.75/1.0 -> 全部 6%
        h=1.5 : σ=0.5 -> 44%，σ=0.75 -> 38%，σ=1.0 -> 25%
        h=2.0 : 全都在 44~50%（几何下界，σ 救不回来）

    结论：σ ≈ 1.5h 足够；h ≥ 1.5 m 时瓶颈变成格点分辨率本身，不是 σ。
    所以这里取 1.5*h，并把"步长别超过 ~1 m"写进调用方的默认参数。
    """
    return max(float(sigma), 1.5 * abs(float(step_m)))


def _score_at(src, tree, T, sigma):
    """在给定变换下算距离场似然分（与 _corr_search 同一打分口径）。"""
    p = transform_pts(T, src)
    d, _ = tree.query(p, k=1)
    return float(np.exp(-(d * d) / (sigma * sigma)).sum())


def _corr_search(src, tree, T0, range_m, step_m, yaw_range_deg, yaw_step_deg, sigma,
                 prior_weight=0.0, z_range_m=0.0, z_step_m=0.5):
    """在 T0 附近的 (x, y, [z,] yaw) 窗口里用距离场似然打分取全局最优。

    候选变换绕【T0 当前位姿自身】旋转，平移是世界系下的直接偏移：

        p' = Rz(dyaw) · R0 · s + t0 + (dx, dy, dz)

    而不是绕世界原点旋转：

        p' = Rz(dyaw) · (R0 · s + t0) + (dx, dy, dz)      # 旧写法，有 bug

    旧写法的杠杆位移是 2·|t0|·sin(dyaw/2)：大场地（|t0| 数十米）里 yaw 偏几度
    就会把整个点云撬动数米，把 ±range_m 的搜索网格整个吃掉，优化器只能选
    "少转一点 + 横向平一段"的折中伪解。实测（experiments/a5）在 |t0| 中位
    24.5 m 的场上，8° 对应 3.4 m 杠杆，失败率 20.1% → 修正后 9.7%。
    详见 docs/研究笔记_时延盆地.md §15.4。

    z_range_m > 0 时把 z 也当作搜索维度（默认关闭，保持旧行为）。

    **为什么需要 z 维**（§17）：距离场是 3D 最近邻距离，z 偏了本该扣分，但这份
    数据的地图里竖直面占 53%、水平面只 12%，z 方向几乎没有约束——z 错 3 m 的分数
    (68) 仍高于 xy 错 1 m 的分数 (67)。而 constrain_3dof 下精配也锁死 z，
    于是 z 初值一旦被延迟带偏就是 100% 失败（dz=0.25 m 即全错，§17.3）。
    实测（70 帧，§17.5）：搜索加 z 后 z=2 m 注入从 100% 失败降到 1%，
    而 xy=2 m 处只从 31% 变到 33%（CI 内）。所以 z 只需要被搜索找到并锁住，
    精配保持 3-DOF 即可。

    实现上把所有候选堆成 (C·M, 3) 一次批量 query：候选数 ×5（z 维）后仍在
    10 Hz 预算内，逐候选循环做不到（§12.3）。
    """
    sigma_eff = _sigma_eff(sigma, step_m)
    R0 = T0[:3, :3]
    t0 = T0[:3, 3]
    xs = _sym_axis(range_m, step_m)
    ys = _sym_axis(range_m, step_m)
    yaws = _sym_axis(yaw_range_deg, yaw_step_deg)
    zs = _sym_axis(z_range_m, z_step_m) if z_range_m > 0 else np.array([0.0])

    M = len(src)
    # 先只做旋转（不平移），平移量随候选广播，避免重复算矩阵乘
    base = (R0 @ src.T).T                       # (M, 3)
    bx, by, bz = base[:, 0], base[:, 1], base[:, 2]

    c_dx, c_dy, c_dyaw = np.meshgrid(xs, ys, yaws, indexing="ij")
    c_dx = c_dx.ravel(); c_dy = c_dy.ravel(); c_dyaw = c_dyaw.ravel()
    if len(zs) > 1:
        # 每个 (dx,dy,dyaw) 复制 len(zs) 份，z 值循环排在最后
        c_dx = np.repeat(c_dx, len(zs)); c_dy = np.repeat(c_dy, len(zs))
        c_dyaw = np.repeat(c_dyaw, len(zs)); c_dz = np.tile(zs, len(xs) * len(ys) * len(yaws))
    else:
        c_dz = np.zeros_like(c_dx)

    C = len(c_dx)
    cs = np.cos(np.radians(c_dyaw)); sn = np.sin(np.radians(c_dyaw))
    # (C*M, 3) 一次 query
    X = (bx[None, :] * cs[:, None] - by[None, :] * sn[:, None]) + t0[0] + c_dx[:, None]
    Y = (bx[None, :] * sn[:, None] + by[None, :] * cs[:, None]) + t0[1] + c_dy[:, None]
    Z = np.broadcast_to(bz[None, :], (C, M)) + t0[2] + c_dz[:, None]
    P = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    # 跨版本：scipy 0.19（车机）不认 workers/n_jobs，统一走 _kdtree_query 回退
    d, _ = _kdtree_query(tree, P, workers=-1)
    sc = np.exp(-(d * d) / (sigma_eff * sigma_eff)).reshape(C, M).sum(axis=1)

    if prior_weight > 0.0:
        # 先验惩罚：自相似场景里，离 T0 越远越该有代价，
        # 避免"结构一样、位置错开"的伪极小以微弱分数胜出。
        # (dx,dy) 是纯世界平移，与 range_m 同量纲，惩罚合理；z 用同一把尺子。
        zr = z_range_m if z_range_m > 0 else max(range_m, 1e-9)
        sc = sc - prior_weight * (
            (c_dx / max(range_m, 1e-9)) ** 2 +
            (c_dy / max(range_m, 1e-9)) ** 2 +
            (c_dz / max(zr, 1e-9)) ** 2 +
            0.5 * (c_dyaw / max(yaw_range_deg, 1e-9)) ** 2)

    b = int(np.argmax(sc))
    dx, dy, dyaw, dz = float(c_dx[b]), float(c_dy[b]), float(c_dyaw[b]), float(c_dz[b])
    best_T = T_from_rt(rot_z(dyaw) @ R0, t0 + np.array([dx, dy, dz]))
    return best_T, float(sc[b]), (dx, dy, dyaw, dz)


def correlative_align(src, map_pts, tree, T0, range_m=1.0, step_m=0.5,
                      yaw_range_deg=5.0, yaw_step_deg=2.5, sigma=0.5,
                      prior_weight=0.0, z_range_m=0.0, z_step_m=0.5):
    """3-DOF 相关匹配（Cartographer 实时相关匹配思路）：
    在 T0 附近暴力搜索 (x, y, [z,] yaw) 窗口，用"距离场似然"打分取全局最优。
    不做梯度下降 → 不会掉进局部极小。range 大时自动"粗到细"（大范围粗搜+局部细搜）。

    z_range_m > 0 时把 z 也作为搜索维度（见 _corr_search 的说明与 §17）。

    返回 (T_best, best_score, score_at_T0, best_offset)。
    第三个分数用于"搜索是否显著优于原初值"的判断，避免把好初值搜坏。
    """
    # 子采样到 ~400 点，控制搜索成本
    if len(src) > 400:
        src = src[::max(1, len(src) // 400)][:400]
    # score0 必须用和 _corr_search 完全相同的打分口径（含 sigma 步长耦合），
    # 否则 prefer_init 的"搜索分数是否高出 margin"会比较两个不可比的数。
    if range_m > 8.0:
        # 粗到细：先大范围粗搜，再局部细搜（处理大误差，同时保持速度）。
        # 级 1 步长不低于 4.0 m 是为了控制候选数（±12m 上若用 1.0 m 就是
        # 24²×yaw 个候选），但它只是"找大致哪个峰"，真解精度由级 2 决定，
        # 所以级 2 的步长必须够细（实测 h2=1.5 -> 25% 失败，h2=1.0 -> 6%）。
        h1 = max(step_m, 4.0)
        Tcoarse, _, _ = _corr_search(src, tree, T0, range_m, h1,
                                     yaw_range_deg, max(yaw_step_deg, 10.0), sigma,
                                     prior_weight=prior_weight)
        Tbest, score, off = _corr_search(src, tree, Tcoarse, min(6.0, range_m), step_m,
                                         min(yaw_range_deg, 10.0), yaw_step_deg, sigma,
                                         prior_weight=prior_weight,
                                         z_range_m=z_range_m, z_step_m=z_step_m)
        score0 = _score_at(src, tree, T0, _sigma_eff(sigma, step_m))
    else:
        Tbest, score, off = _corr_search(src, tree, T0, range_m, step_m,
                                         yaw_range_deg, yaw_step_deg, sigma,
                                         prior_weight=prior_weight,
                                         z_range_m=z_range_m, z_step_m=z_step_m)
        score0 = _score_at(src, tree, T0, _sigma_eff(sigma, step_m))
    return Tbest, score, score0, off


def correlative_multiscale_align(src, map_pts, map_normals, tree, T0,
                                 corr=(1.0, 0.5), corr_yaw=(5.0, 2.5),
                                 fine=(0.4, 30), constrain_3dof=False,
                                 prior_weight=0.0, prefer_init=False, init_margin=0.15,
                                 fine_dof=None, z_range_m=0.0, z_step_m=0.5,
                                 corr_yaw2=None):
    """相关粗配 + 点对面精配。

    prefer_init=True（首帧/重定位）时：只有搜索分数比 T0 自身高出一个 margin，
    才允许改用搜索结果；否则保留初值，避免把可信的手动/全局初值搜到伪极小。

    fine_dof：覆盖精配的自由度。默认按 constrain_3dof 决定（3-DOF 时为 x/y/yaw）。
    LOST 找回阶段传 (3, 4)（只解平移），原因见 on_scan 里的注释：
    点对面精配里的 yaw 是完全自由的，长直走廊对 yaw 约束极弱，几十次迭代足以把
    航向滑走几十度、锁到"结构一样但朝向错开"的伪极小上（实测偏 40°、inlier 仍 0.78）。

    z_range_m > 0 时搜索把 z 也作为一维（§17）。注意精配**默认仍锁 z**
    （fine_dof 不含 5）：实测放开精配 z 收益不大（F vs D 几乎相同），
    却会在 xy 大偏移时多一个自由度、更容易在盆内跑偏。

    corr_yaw2=(y2_range, y2_step[, y2_trans])：yaw 两级搜索（粗定 + 局部细化）。
    reloc 窗口宽（±15°/±5 m），单级细 yaw 网格要 3025 个候选、254 ms，过预算。
    改为先粗（如 ±15°/7.5°）再在粗解上局部细搜（如 ±5°/1.25°、平移收到 ±2 m），
    失败率与单级细网格相同（90 帧 d=2 m：17% vs 17%），耗时 255→114 ms
    （a1_reloc_yaw2stage.json）。y2_trans 缺省 2.0。**只精配一次**。
    """
    if corr_yaw2 is not None:
        y2_range, y2_step = float(corr_yaw2[0]), float(corr_yaw2[1])
        y2_trans = float(corr_yaw2[2]) if len(corr_yaw2) > 2 else 2.0
        T1, _, _, _ = correlative_align(
            src, map_pts, tree, T0,
            range_m=corr[0], step_m=corr[1],
            yaw_range_deg=corr_yaw[0], yaw_step_deg=corr_yaw[1],
            prior_weight=prior_weight, z_range_m=z_range_m, z_step_m=z_step_m)
        T2, score, score0, _ = correlative_align(
            src, map_pts, tree, T1,
            range_m=min(y2_trans, corr[0]), step_m=corr[1],
            yaw_range_deg=y2_range, yaw_step_deg=y2_step,
            prior_weight=0.0, z_range_m=z_range_m, z_step_m=z_step_m)
        if prefer_init and score < score0 * (1.0 + init_margin):
            T2 = T0
        dof = fine_dof if fine_dof is not None else ((2, 3, 4) if constrain_3dof else None)
        T, inlier, rms = point_to_plane(src, map_pts, map_normals, tree, T2,
                                        max_dist=fine[0], iters=fine[1], dof=dof)
        return T, inlier, rms, score, score0
    Tcorr, score, score0, off = correlative_align(
        src, map_pts, tree, T0,
        range_m=corr[0], step_m=corr[1],
        yaw_range_deg=corr_yaw[0], yaw_step_deg=corr_yaw[1],
        prior_weight=prior_weight,
        z_range_m=z_range_m, z_step_m=z_step_m)
    if prefer_init and score < score0 * (1.0 + init_margin):
        Tcorr = T0
    dof = fine_dof if fine_dof is not None else ((2, 3, 4) if constrain_3dof else None)
    T, inlier, rms = point_to_plane(src, map_pts, map_normals, tree, Tcorr,
                                    max_dist=fine[0], iters=fine[1], dof=dof)
    return T, inlier, rms, score, score0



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
    # 两级 ICP：先粗后细（与手写 numpy 版本一致）
    T, _, _ = open3d_align(src, map_pts, map_normals, Tcoarse,
                           max_dist=coarse[0], iters=max(15, coarse[1]), method=method)
    if constrain_3dof:
        T = project_3dof(T)
    T, inlier, rms = open3d_align(src, map_pts, map_normals, T,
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
    # 固定用 RandomState(0)：numpy 1.13 无 default_rng，且两者产生的点序列不同。
    # 统一后本机(py3.11/numpy1.26)与车机(py3.6/numpy1.13)自检点云完全一致、结果可比。
    rng = np.random.RandomState(0)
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
    # 真实在线路径 (hierarchical_reloc) 自带 yaw 搜索；自检也开启，
    # 否则纯点对面在 18° 航向偏差下会掉进错误极小(实测 67°)，属用例缺陷而非算法问题。
    T_est, inlier, rms = multiscale_align(scan_sensor, pts, nrm, tree, T0,
                                          yaw_search=(5.0, 40.0))
    et, er = _report(T_est, T_true)
    print(f"  初值 2.24 m/30°(含yaw搜索) -> 平移误差 {et*100:.2f} cm，旋转误差 {er:.2f}°，"
          f"内点 {inlier*100:.1f}%，rms {rms*100:.1f} cm")
    ok = et < 0.05 and er < 1.0

    # umeyama 回归：H = (dst-μd)ᵀ(src-μs) = Σᵀ，正确旋转是 U Vᵀ。
    # 旧实现返回 Rᵀ，在非小角度下会把粗配准转反（本回归专门防这个 bug 回归）。
    S = rng.normal(size=(300, 3))
    R0 = rot_z(37) @ rodrigues(np.array([0.1, -0.2, 0.05]))
    t0 = np.array([1.0, -0.5, 0.2])
    D = (R0 @ S.T).T + t0
    Re, te = umeyama(S, D)
    u_rot = float(np.linalg.norm(Re - R0))
    u_t = float(np.linalg.norm(te - t0))
    print(f"  umeyama 回归：|R-Re|={u_rot:.2e}，|t-te|={u_t:.2e}")
    ok = ok and u_rot < 1e-8 and u_t < 1e-8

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
    rng = np.random.default_rng(1) if hasattr(np.random, "default_rng") else np.random.RandomState(1)   # 固定视点：route_base 上该视点单帧 ICP + yaw 搜索稳定收敛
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

    # 3) correlative（当前默认算法）：小初值 + 先验惩罚
    T_est3, inlier3, rms3, score3, score03 = correlative_multiscale_align(
        scan, pts, nrm, tree, T0,
        corr=(1.0, 0.5), corr_yaw=(5.0, 1.25), fine=(0.4, 30),
        constrain_3dof=True, prior_weight=40.0, prefer_init=True)
    et3, er3 = _report(T_est3, T_true)
    print(f"  [correlative] 初值 0.3m/7° -> 平移 {et3*100:.2f}cm 旋转 {er3:.2f}° "
          f"内点 {inlier3*100:.1f}% rms {rms3*100:.1f}cm score {score3:.0f}/{score03:.0f}")
    ok_c = et3 < 0.15 and er3 < 2.0
    ok &= ok_c
    print("  [correlative] 结果:", "OK" if ok_c else "有问题")

    # 4) 搜索网格/确认逻辑的单元回归
    ax = _sym_axis(5.0, 1.5)
    ok_grid = bool(ax.min() <= -5.0 and ax.max() >= 5.0)
    Ta = T_from_rt(rot_z(0.0), [0.0, 0.0, 0.0])
    Tb = T_from_rt(rot_z(2.0), [0.3, 0.0, 0.0])
    Tc = T_from_rt(rot_z(0.0), [2.0, 0.0, 0.0])
    ok_agree = _cands_agree([Ta, Tb], 0.5, 3.0) and not _cands_agree([Ta, Tc], 0.5, 3.0)
    print(f"  [单元] 对称网格 ±{max(abs(ax.min()), abs(ax.max())):.1f}m，"
          f"候选一致性检查 {'OK' if ok_agree else '有问题'}")
    ok &= ok_grid and ok_agree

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
    # tf2_ros 的 C 扩展 _tf2 只编译了 py2.7 版，车机 python3 下无法导入
    # (ImportError: dynamic module does not define module export function PyInit__tf2)。
    # TF 只用于 RViz 显示，不影响定位输出；py3 下回退到直接发 /tf 的最小广播器。
    try:
        import tf2_ros
    except ImportError:
        tf2_ros = None
    import sensor_msgs.point_cloud2 as pc2
    from geometry_msgs.msg import (Point, PoseStamped, PoseWithCovarianceStamped,
                                   TransformStamped)
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header, String, Bool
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
    # 阈值默认值与 config/map_localizer.yaml 保持一致（历史上两处长期不一致，
    # 导致"代码默认"与"线上实际"两套数字，论文口径都说不清）。
    # 0.55/0.45 来自 a6 时间留出标定：图内独立观测 inlier min 0.957，
    # 场地外伪匹配 max 0.29。旧 lost_inlier=0.2 < 0.29 → 场外会被当有效跟踪。
    good_inlier = float(rospy.get_param("~good_inlier", 0.55))
    lost_inlier = float(rospy.get_param("~lost_inlier", 0.45))
    max_rms = rospy.get_param("~max_rms", 0.25)
    # 可匹配性门控（红线）：精配 inlier 低于此值 → 判 OUT_OF_MAP，冻结 T、不上报位姿。
    # 依据 a6：图内独立观测 inlier 最低 0.932~0.957，场地外伪匹配最高 0.29，
    # 0.55 落在真空带，零误伤。旧 lost_inlier=0.2 低于场外 inlier(0.29)，
    # 会让"图外"被当有效跟踪并发布伪位姿——这是必须堵的洞。
    out_of_map_inlier = float(rospy.get_param("~out_of_map_inlier", 0.55))
    yaw_search_step = rospy.get_param("~yaw_search_step", 5.0)
    yaw_search_range = rospy.get_param("~yaw_search_range", 35.0)
    jump_max_dist = rospy.get_param("~jump_max_dist", 0.5)
    jump_max_deg = rospy.get_param("~jump_max_deg", 30.0)
    sc_db_path = rospy.get_param("~scan_context_db", "")
    lost_sc_thresh = rospy.get_param("~lost_sc_thresh", 10)
    match_hz = rospy.get_param("~match_hz", 1.0)
    constrain_3dof = rospy.get_param("~constrain_3dof", True)
    z_mode = str(rospy.get_param("~z_mode", "auto"))
    refine_z_max = float(rospy.get_param("~refine_z_max", 1.0))
    map_sensor_z = float(rospy.get_param("~map_sensor_z", 0.0))
    plane_z = float(rospy.get_param("~plane_z", 0.0))
    project_output_3dof = bool(rospy.get_param("~project_output_3dof", True))
    sensor_height = float(rospy.get_param("~sensor_height", 0.0))
    ground_grid_res = float(rospy.get_param("~ground_grid_res", 1.0))
    ground_spread_max = float(rospy.get_param("~ground_spread_max", 30.0))
    sensor_height_max = float(rospy.get_param("~sensor_height_max", 5.0))
    auto_fallback_z_mode = str(rospy.get_param("~auto_fallback_z_mode", "anchor"))
    filter_ground = rospy.get_param("~filter_ground", False)
    ground_nz_thresh = rospy.get_param("~ground_nz_thresh", 0.7)
    filter_flat = rospy.get_param("~filter_flat", False)
    flat_curv_thresh = rospy.get_param("~flat_curv_thresh", 0.01)
    matcher = rospy.get_param("~matcher", "icp")
    open3d_method = rospy.get_param("~open3d_method", "point_to_plane")
    corr_range = rospy.get_param("~corr_range", 1.0)
    corr_step = rospy.get_param("~corr_step", 0.5)
    corr_yaw_range = rospy.get_param("~corr_yaw_range", 5.0)
    corr_yaw_step = rospy.get_param("~corr_yaw_step", 1.25)
    corr_reloc_range = rospy.get_param("~corr_reloc_range", 5.0)
    # 重定位窗口的步长判据：半步长(step/2) 必须落进精配**平移**盆地。
    # 平移盆地中位 ~0.85 m（a1_extrap.json），所以 h 不能超过 ~1.0 m。
    # 实测 90 干净帧、d=2 m、dyaw≡0（隔离 yaw）：h=1.5 → 29% 失败，
    # h=1.0 → 8%，h=0.5 → 6% 但耗时 252→632 ms（a1_reloc_transstep.json）。
    # ⇒ 取 1.0。注意 yaml 里曾是 1.5（2020 年旧值，从未随代码默认更新，
    # 那份配置下 reloc 的失败率高 21pp），已在本次一并改为 1.0。
    corr_reloc_step = rospy.get_param("~corr_reloc_step", 1.0)
    corr_reloc_yaw_range = rospy.get_param("~corr_reloc_yaw_range", 15.0)
    # reloc 的 yaw 也用两级网格（下面 corr_yaw2）：粗 7.5° 定峰、细 1.25° 落盆。
    corr_reloc_yaw_step = rospy.get_param("~corr_reloc_yaw_step", 7.5)
    # reloc yaw 第二级：范围/步长/平移收缩。单级 1.25° 要 254 ms，
    # 两级 114 ms 且失败率相同（a1_reloc_yaw2stage.json，90 帧）。
    corr_reloc_yaw2_range = rospy.get_param("~corr_reloc_yaw2_range", 5.0)
    corr_reloc_yaw2_step = rospy.get_param("~corr_reloc_yaw2_step", 1.25)
    corr_reloc_yaw2_trans = rospy.get_param("~corr_reloc_yaw2_trans", 2.0)
    # ---- 层级重定位（向量化三级搜索，替代旧 try_scan_context 小窗匹配）----
    # 实测：旧路线把 SC 位姿当 T0 再小窗修正，窗口放大到 ±10 m/±180° 仍全失败
    # （inlier 0.01~0.18）；改层级搜索后 +120/-80 m 注入 err 1.74→0.06 m。
    # 车机 scipy 0.19 串行：full-100 级 1 约 24.7s 太慢，故在线用 n_coarse=60 降采样。
    reloc_xy = float(rospy.get_param("~reloc_xy", 10.0))
    reloc_xy_step = float(rospy.get_param("~reloc_xy_step", 2.5))
    reloc_z = float(rospy.get_param("~reloc_z", 2.0))
    reloc_z_step = float(rospy.get_param("~reloc_z_step", 1.0))
    reloc_yaw_step = float(rospy.get_param("~reloc_yaw_step", 7.5))
    reloc_n_coarse = int(rospy.get_param("~reloc_n_coarse", 100))
    reloc_xy_step3 = float(rospy.get_param("~reloc_xy_step3", 0.2))
    reloc_z_step3 = float(rospy.get_param("~reloc_z_step3", 0.1))
    reloc_yaw_step3 = float(rospy.get_param("~reloc_yaw_step3", 0.5))
    reloc_n_coarse3 = int(rospy.get_param("~reloc_n_coarse3", 300))
    reloc_workers = int(rospy.get_param("~reloc_workers", -1))
    use_filter = rospy.get_param("~use_filter", True)
    local_radius = rospy.get_param("~local_radius", 60.0)
    motion_gate = rospy.get_param("~motion_gate", 0.1)
    motion_gate_max_still = rospy.get_param("~motion_gate_max_still", 10.0)
    odom_max_dt = rospy.get_param("~odom_max_dt", 0.15)
    corr_prior = rospy.get_param("~corr_prior", 0.10)
    reloc_confirm = int(rospy.get_param("~reloc_confirm", 2))
    reloc_consist_dist = rospy.get_param("~reloc_consist_dist", 0.5)
    reloc_consist_deg = rospy.get_param("~reloc_consist_deg", 3.0)
    reloc_max_tries = int(rospy.get_param("~reloc_max_tries", 6))
    reloc_init_margin = rospy.get_param("~reloc_init_margin", 0.15)
    max_reloc_jump = float(rospy.get_param("~max_reloc_jump", 30.0))
    max_reloc_jump_yaw = float(rospy.get_param("~max_reloc_jump_yaw", 60.0))
    lost_freeze_after = int(rospy.get_param("~lost_freeze_after", 5))
    lost_reloc_enable = bool(rospy.get_param("~lost_reloc_enable", False))
    # ---- LOST 恢复（本仓库新增）----
    # 旧逻辑：lost_count 一旦超过 lost_freeze_after 就冻结 T 且永不恢复（lost_reloc_enable
    # 默认 false），LIO 一旦跳 8m 就"永久 LOST"。这里改成"冻结一段时间后重新尝试找回"：
    #   recover_after_s : 冻结持续多少秒后自动再开一次找回（0=关闭，保持旧行为）
    #   recover_range_m : 找回时用的相关匹配平移半径(m)，默认覆盖常见 LIO 跳变
    #   recover_max_step: 找回一次最多重试多少个配准周期（用完回到冻结，避免空耗 CPU）
    #   odom_sanity_*   : LIO 自身合理性检查（z / roll-pitch 越界判为 LIO 坏了）
    recover_after_s = float(rospy.get_param("~recover_after_s", 8.0))
    recover_range_m = float(rospy.get_param("~recover_range_m", 12.0))
    # 找回阶段的搜索步长。必须显著小于点对面精配的收敛盆地（实测 ~1 m）：
    # 搜索只负责把种子送进盆地，步长 1.5 m 时种子偏差中位 0.53 m，1 m 偏移
    # 失败率 25%；步长 1.0 m 降至 6%（experiments/a5/a5_step_sweep.py）。
    recover_step = float(rospy.get_param("~recover_step", 1.0))
    recover_max_step = int(rospy.get_param("~recover_max_step", 20))
    # 找回阶段是否把 z 也作为搜索维度。
    # 线上是 constrain_3dof（精配锁 z），若初值 z 被延迟/坡道带偏，则无论 xy 多准，
    # 3D 误差都修不回来：实测 dz=0.25 m 就 100% 判失败（§17.3）。地图里竖直面占 53%、
    # 水平面仅 12%，距离场对 z 几乎无惩罚（z 错 3 m 的分数仍高于 xy 错 1 m），
    # 所以这只能靠搜索修：搜索加 z 后 dz=2 m 的失败率 100% → 1%（§17.5）。
    # 范围取 ±1.0 m：真实延迟 δ=100 ms 时 90% 的帧 |dz|<0.4 m，±1 m 已覆盖。
    # 精配仍锁 z（收益极小且会在 xy 大偏移时跑偏），见 correlative_multiscale_align。
    recover_z_range = float(rospy.get_param("~recover_z_range", 1.0))
    recover_z_step = float(rospy.get_param("~recover_z_step", 0.5))
    # 找回阶段的 yaw 搜索半径(deg)。为什么明显小于 corr_reloc_yaw_range(15)：
    # T_map_camera_init 在本架构里近似常量，LIO 世界系跳变是纯刚性平移，
    # 找回应主要改 T 的平移、yaw 只该有配准残差。放宽 yaw 会让搜索锁到
    # "结构相同、朝向错开"的伪极小（实测在长直走廊上偏 40°、inlier 仍有 0.78，
    # 靠 inlier 和 reloc_confirm 都拦不住）。
    recover_yaw_range = float(rospy.get_param("~recover_yaw_range", 5.0))
    odom_sanity_enable = bool(rospy.get_param("~odom_sanity_enable", True))
    odom_sanity_abs_z = float(rospy.get_param("~odom_sanity_abs_z", 60.0))
    odom_sanity_rp_deg = float(rospy.get_param("~odom_sanity_rp_deg", 35.0))
    global_reloc_enable = bool(rospy.get_param("~global_reloc_enable", True))
    sc_min_dist = rospy.get_param("~sc_min_dist", 0.60)
    # SC 只做锚点召回，精配 inlier 才是判据（实测正确地点的 SC 距离就是 0.51，
    # 错误地点 0.547，单靠 SC 分不开）。因此：
    #   sc_min_dist      0.60：召回上界（本场景 0.51 可召回，留余量）
    #   sc_merge_dist    5.0 m：平面聚类半径，同一地点的相邻建图帧合并
    #   sc_max_places    3  ：最多尝试 3 个不同地点
    #   sc_topk          20 ：ring_key 近邻数（聚类需要足够样本覆盖同地点多帧）
    sc_merge_dist = float(rospy.get_param("~sc_merge_dist", 5.0))
    sc_max_places = int(rospy.get_param("~sc_max_places", 3))
    sc_topk = int(rospy.get_param("~sc_topk", 20))
    # 早退阈值：精配 inlier ≥ 此值即认定干净命中，不再跑后续候选（车机每候选约 +4.5 s）
    sc_early_exit_inl = float(rospy.get_param("~sc_early_exit_inl", 0.90))
    # ---- GPS 当真值用（用户要求：更多相信 GPS，结合 IMU/雷达不丢定位）----
    # 红线不变：/localization/pose 只在"雷达真匹配上"时发布。
    # GPS 只在两处起作用，都不碰底盘、不伪造可信位姿：
    #   1) 学 map↔ENU 刚体变换（跟踪期用 TRACKING 位姿 × GPS 同帧配对拟合）
    #   2) 失配/LOST 时用学到的变换把 GPS 位姿变成找回**锚点**（仍需配准确认）
    gnss_topic = str(rospy.get_param("~gnss_topic", "/viz/gnss_enu"))
    gnss_enable = bool(rospy.get_param("~gnss_enable", True))
    # 轨迹连续性：短时失配（无匹配）时用"上次好位姿 + 当前 LIO 里程"死推算，
    # 只发到 /localization/pose_deadreckon（明确标记、不冒充 TRACKING）。
    # 这是纯里程外推，2~5 s 内漂移厘米级，足以让轨迹不断线。
    pose_extrapolate = bool(rospy.get_param("~pose_extrapolate", True))
    extrapolate_max_s = float(rospy.get_param("~extrapolate_max_s", 6.0))
    # 学 map↔ENU 需要的最少配对帧数 / 允许的拟合残差(m) / GPS 锚点最多试几次
    gnss_min_pairs = int(rospy.get_param("~gnss_min_pairs", 40))
    gnss_max_resid = float(rospy.get_param("~gnss_max_resid", 3.0))
    gnss_seed_tries = int(rospy.get_param("~gnss_seed_tries", 3))
    gnss_max_age = float(rospy.get_param("~gnss_max_age", 2.0))
    gnss_keep_pairs = int(rospy.get_param("~gnss_keep_pairs", 1200))
    gnss_max_yaw_resid = float(rospy.get_param("~gnss_max_yaw_resid", 20.0))
    reloc_method = rospy.get_param("~reloc_method", "scan_context")
    global_voxel = rospy.get_param("~global_voxel", 1.0)
    global_src_voxel = rospy.get_param("~global_src_voxel", 0.5)
    global_max_corr = rospy.get_param("~global_max_corr", 1.0)
    map_frame = rospy.get_param("~map_frame", "map")
    lio_frame = rospy.get_param("~lio_frame", "camera_init")

    # 先把 TF 广播器建起来并立刻发一次 TF：让 "map" 帧一启动就存在，
    # 否则 RViz（Fixed Frame=map）在加载大地图期间会一直报 "No TF data"。
    state = {"T": t_identity(), "have": False, "first": False, "label": "INIT",
             "T_cb": None, "pending": None, "inlier": 0.0, "rms": 9e9, "lost_count": 0,
             "last_match": None, "kf": None, "z_frozen": None, "path_last": None,
             "reject_streak": 0, "match_T_cb": None, "motion": 0.0,
             "odom_buf": [], "ready": False, "reloc_cand": [], "reloc_tries": 0,
             "still_since": None, "score": 0.0, "score0": 0.0,
             "first_source": None, "T_valid": False, "health": True,
             # 推算（短时失配不断线）+ GPS 真值锚点
             "last_good": None, "last_good_T_cb": None, "extrap_left": 0.0,
             "last_good_ts": 0.0,
             "gnss": None, "gnss_pairs": [], "gnss_fit": None,
             "gnss_seed_left": 0, "gnss_seed_T": None,
             # ---- LOST 恢复 / LIO 健康 ----
             "frozen_since": None, "recover_left": 0, "odom_bad": False,
             "odom_bad_reason": ""}
    if tf2_ros is not None:
        tfb = tf2_ros.TransformBroadcaster()
    else:
        # py3 回退：直接发 /tf（TFMessage），行为与 TransformBroadcaster 等价
        from tf2_msgs.msg import TFMessage
        _tf_pub = rospy.Publisher("/tf", TFMessage, queue_size=10)

        class _TfFallback(object):
            def sendTransform(self, ts):
                _tf_pub.publish(TFMessage(transforms=[ts]))
        tfb = _TfFallback()
        rospy.loginfo("[map_localizer] py3 环境：tf2_ros 不可用，使用 /tf 直发回退")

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

    # z 策略（必须在 filter_ground 删地面点之前决定是否建地面网格）
    ground_grid = None
    if z_mode == "auto":
        z_mode = "ground"   # 先按 ground 试建地面网格，下面按实测质量决定是否退回 plane
        auto_pick = True
    else:
        auto_pick = False
    if z_mode == "ground":
        ground_grid = GroundGrid(map_pts, map_normals, res=ground_grid_res,
                                 nz=ground_nz_thresh)
        rospy.loginfo("[map_localizer] 地面网格：格 %d 个，z 低分位 %.1f 中位 %.1f 高低位差 %.1f，"
                      "栅格 %.1f m", ground_grid.n_cells, ground_grid.z_low,
                      ground_grid.default, ground_grid.z_spread, ground_grid_res)
        auto_h = sensor_height <= 0.0
        if auto_h:
            # 用地面网格的低分位（最底层的道路）反推雷达高度；起点格子可能是结构物，不用 (0,0)
            sensor_height = -ground_grid.z_low
        rospy.loginfo("[map_localizer] z 模式 ground：雷达对地高度 %.2f m（%s，地面低分位 %.2f m）",
                      sensor_height, "自动" if auto_h else "参数指定", ground_grid.z_low)
        # 防呆：车顶雷达对地高度物理上只有 0.3~5m。如果派生出的高度远大于此，说明**先验地图
        # 自身的 z 已经漂了**（实测 loc_robust_1123_222906 的 z 漂到 -300m，地面 2% 分位
        # -246m → 高度 220m），此时 ground 模式会把 T_z 抬到 200m 外：局部子图取空、
        # inlier 恒为 0、整段彻底 LOST（实测 TRACKING 0 帧）。
        # 另外注意：相关匹配虽然只搜索 x/y/yaw，但打分是 3D 最近邻距离，z 错了评分一样崩，
        # 所以 ground 的 z 一旦不可信，xy 配准会一起废——不能只当"z 差点"处理。
        # 这两种情况下 ground 模式都不可信。但"退回哪个"很关键，实测结论如下
        # （docs/研究笔记_时延盆地.md §17.8，a5_z_correct.py / a5_z_fix.py，92 帧）：
        #   - T_map_camera_init 的真实 z 恒 ≈0（-0.84..1.00m），因为地图与 LIO 同源。
        #   - anchor（锁 T_z=const≈0）→ 19/92 帧 base>0.12；
        #   - plane（锁机体系 z=plane_z，即 T_z=-T_cb.z）→ **84/92 帧 base>0.12**。
        #     plane 把 T_z 设成 -T_cb.z，而 T_cb.z 在漂图上漂到 -286m，
        #     于是 T_z 被推到 +286m，点云抬到几百米高空，xy 配准一起崩。
        #   - Spearman(|T_cb.z|, plane 下 base)=0.989：LIO 漂多少 plane 就错多少。
        # 所以退化时必须退回 anchor（锁偏置），绝不能退回 plane。
        # auto_fallback_z_mode 可改为 plane 仅供特殊场景显式覆盖。
        bad_height = sensor_height > sensor_height_max
        bad_spread = ground_grid.z_spread > ground_spread_max
        if bad_height or bad_spread:
            fallback = auto_fallback_z_mode if auto_fallback_z_mode in ("anchor", "plane") else "anchor"
            rospy.logerr("[map_localizer] 先验地图 z 不可信（%s）→ ground 模式不可用，"
                         "自动退回 z_mode=%s"
                         "（anchor 锁 T_z 偏置≈0，实测 19/92 帧失配；plane 会 84/92 帧失配）。"
                         "要真正修 z，需重建 z 自洽的先验地图",
                         ("雷达对地高度 %.1f m 不合理（车顶 0.3~5m，地面低分位 %.1f，中位 %.1f）"
                          % (sensor_height, ground_grid.z_low, ground_grid.default))
                         if bad_height else
                         ("地面网格高低位差 %.1f m > %.1f m，局部地面随航程漂移（v4 正常图 ~4.5m）"
                          % (ground_grid.z_spread, ground_spread_max)),
                         fallback)
            z_mode = fallback
        elif auto_pick:
            rospy.loginfo("[map_localizer] z_mode=auto → 选用 ground（地面网格高低位差 %.1f m ≤ %.1f、"
                          "雷达对地高度 %.2f m ≤ %.1f 均在合理范围）",
                          ground_grid.z_spread, ground_spread_max,
                          sensor_height, sensor_height_max)
    if z_mode == "plane":
        rospy.loginfo("[map_localizer] z 模式 plane：机体系 z 恒为 %.2f m"
                      "（每帧 T_z=plane_z-T_cb.z，屏蔽 LIO z 漂移）", plane_z)
    elif z_mode == "anchor":
        rospy.loginfo("[map_localizer] z 模式 anchor：首次初始化定住 T_z=%.2f - T_cb.z，"
                      "之后跟踪/重定位保持同一高度偏置（2D Pose 的 z 不参与）", map_sensor_z)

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
    if not global_reloc_enable:
        rospy.logwarn("[map_localizer] global_reloc_enable=false：跳过 Scan Context / FPFH 初始化，"
                      "无初值时等 2D Pose Estimate")
    elif sc_db_path and os.path.exists(sc_db_path):
        import scan_context as SC
        sc_db = SC.ScanContextDB.load(sc_db_path)
        rospy.loginfo("[map_localizer] 已加载 Scan Context 库（%d 帧）", len(sc_db.poses))
    else:
        rospy.logwarn("[map_localizer] 未加载 Scan Context 库（~scan_context_db 未指定/不存在）")

    # 全局配准（KISS-Matcher 思路）：FPFH 特征地图缓存，用于首帧/LOST 的全局重定位
    global_tgt_pcd = None
    global_tgt_fpfh = None
    if global_reloc_enable and reloc_method == "open3d":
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
    # 推算位姿（短时失配时用 LIO 里程外推，供看板轨迹不断线）。**不是**可信定位：
    # 只在 /localization/pose 停发的空档发布，state.json 里会明确标 stale=1。
    pub_pose_dr = rospy.Publisher("/localization/pose_deadreckon",
                                  PoseWithCovarianceStamped, queue_size=5)
    pub_aligned = rospy.Publisher("/localization/aligned_cloud", PointCloud2, queue_size=2)
    pub_status = rospy.Publisher("/localization/status", String, queue_size=5)
    pub_map = rospy.Publisher("/prior_map_cloud", PointCloud2, queue_size=1, latch=True)
    pub_path = rospy.Publisher("/localization/path", Path, queue_size=5)
    pub_marker = rospy.Publisher("/localization/vehicle_marker", Marker, queue_size=5)
    pub_ready = rospy.Publisher("/localization/ready", Bool, queue_size=1, latch=True)
    pub_health = rospy.Publisher("/localization/health", Bool, queue_size=1, latch=True)
    path_msg = Path()
    path_msg.header.frame_id = map_frame
    # 先验地图一次性（锁存）发布给 RViz：显示用更粗体素，减少遮挡、加快渲染
    map_display = voxel_downsample(map_pts, display_voxel) if display_voxel > voxel else map_pts
    pub_map.publish(pc2.create_cloud_xyz32(
        Header(stamp=rospy.Time.now(), frame_id=map_frame),
        map_display.astype(np.float32)))
    rospy.loginfo("[map_localizer] 先验地图已发布到 /prior_map_cloud（显示 %d 点，体素 %.2f m）",
                  len(map_display), display_voxel)

    # ==================== GPS 当真值用 ====================
    # 只在两处用 GPS，都不影响红线（/localization/pose 仍只发雷达真匹配的位姿）：
    #   1) 学 map↔ENU 变换：跟踪期把"当前 TRACKING 位姿"与"同帧 GPS(ENU)"配对拟合
    #   2) LOST/失配时用该变换把 GPS 位姿转成找回锚点（仍要配准确认才采纳）
    # ENU→map 是刚体：p_map = R(yaw_e2m)·p_enu + [tx,ty]（z 不参与）
    def _wrap_pi(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _fit_gnss(pairs):
        """用（GPS ENU 位置, map 位置）拟合 map↔ENU 刚体，并**同时学航向偏差**。

        航向为什么要学：0x601 的 H 可能是"自北顺时针的罗盘航向"，也可能是
        "自东逆时针的 ENU 航向"，两者差一个反射(sign)+90°；再加 GPS 天线
        与车体的安装偏角，硬编码公式必然偏。这里对两种约定各拟合一次圆周
        偏差，取残差小的那个，全程不依赖 CAN 协议约定。
        pair = (p_enu[2], p_map[2], yaw_gnss_rad, yaw_map_rad)
        """
        P = np.array([p[0] for p in pairs], dtype=np.float64)   # (E,N)
        Q = np.array([p[1] for p in pairs], dtype=np.float64)   # (x,y)
        if len(P) < 3:
            return None
        c = P.mean(axis=0)
        d = Q.mean(axis=0)
        Pc = P - c
        Qc = Q - d
        num = float(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0]))
        den = float(np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1]))
        yaw = math.atan2(num, den) if (abs(num) + abs(den)) > 1e-12 else 0.0
        cs, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[cs, -sn], [sn, cs]], dtype=np.float64)
        t = d - R.dot(c)
        res = Q - (P.dot(R.T) + t)
        rms = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
        # 航向偏差：只用"有运动"的样本（量到 GPS 航向才可信，停车时航向是噪声）
        hd = [(float(p[2]), float(p[3])) for p in pairs if len(p) >= 4]
        yaw_sign, yaw_bias, yaw_rms, yaw_n = 1.0, 0.0, 0.0, 0
        if len(hd) >= 5:
            best = None
            for sign in (1.0, -1.0):
                diffs = [_wrap_pi(phi - sign * psi) for psi, phi in hd]
                s = sum(math.sin(x) for x in diffs)
                c2 = sum(math.cos(x) for x in diffs)
                bias = math.atan2(s, c2)
                resid = [_wrap_pi(x - bias) for x in diffs]
                rr = float(np.sqrt(np.mean([x * x for x in resid])))
                if best is None or rr < best[2]:
                    best = (sign, bias, rr)
            yaw_sign, yaw_bias, yaw_rms = best[0], best[1], best[2]
            yaw_n = len(hd)
        return {"R": R, "t": t, "yaw_deg": math.degrees(yaw), "n": len(P), "rms": rms,
                "yaw_sign": yaw_sign, "yaw_bias": yaw_bias,
                "yaw_rms_deg": math.degrees(yaw_rms), "yaw_n": yaw_n}

    def _gnss_to_map(gxy):
        fit = state["gnss_fit"]
        if fit is None:
            return None
        xy = fit["R"].dot(np.asarray(gxy, dtype=np.float64)) + fit["t"]
        return xy

    def on_gnss(msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        state["gnss"] = {"E": p.x, "N": p.y, "H": p.z, "yaw": yaw,
                         "speed": msg.twist.twist.linear.x, "stamp": time.time()}

    def _gnss_learn():
        """跟踪期用（TRACKING 位姿, GPS ENU）配对拟合 map↔ENU。"""
        g = state["gnss"]
        if g is None or (time.time() - g["stamp"]) > gnss_max_age:
            return
        if state["label"] not in ("TRACKING", "DEGRADED"):
            return
        if not state["T_valid"] or state["T_cb"] is None:
            return
        T_body = compose(state["T"], state["T_cb"])
        mp = T_body[:2, 3]
        gp = np.array([g["E"], g["N"]], dtype=np.float64)
        # map 系航向：0=+x，逆时针正。从 T_body 的旋转矩阵取。
        yaw_map = math.atan2(T_body[1, 0], T_body[0, 0])
        pairs = state["gnss_pairs"]
        # 去重：位置没变（停车）不重复累加，避免停车把样本撑成单一位置（拟合退化）
        if pairs and float(np.linalg.norm(pairs[-1][0] - gp)) < 1.5:
            return
        pairs.append((gp, mp.copy(), float(g["yaw"]), yaw_map))
        if len(pairs) > gnss_keep_pairs:
            del pairs[:len(pairs) - gnss_keep_pairs]
        if len(pairs) >= gnss_min_pairs and len(pairs) % 10 == 0:
            fit = _fit_gnss(pairs)
            if fit is None:
                return
            if fit["rms"] > gnss_max_resid:
                rospy.logwarn_throttle(10.0,
                    "[map_localizer] GPS 真值拟合残差过大（%.2f m > %.2f，%d 对）"
                    "→ 暂不给 GPS 锚点（可能 GPS 跳变或 map≠ENU 有旋转外其他畸变）",
                    fit["rms"], gnss_max_resid, fit["n"])
                return
            if fit["yaw_n"] >= 5 and fit["yaw_rms_deg"] > gnss_max_yaw_resid:
                rospy.logwarn_throttle(10.0,
                    "[map_localizer] GPS 航向拟合残差过大（%.1f° > %.1f°，%d 对）"
                    "→ 位置可用，但航向不可信：LOST 找回会先用位置、朝向按 LIO 走",
                    fit["yaw_rms_deg"], gnss_max_yaw_resid, fit["yaw_n"])
                fit["yaw_trust"] = False
            else:
                fit["yaw_trust"] = True
            old = state["gnss_fit"]
            state["gnss_fit"] = fit
            if old is None:
                rospy.loginfo("[map_localizer] GPS 真值就绪：map↔ENU yaw=%.1f° t=(%.1f,%.1f) "
                              "残差 %.2f m（%d 对）；航向约定 sign=%+d bias=%.1f° 残差 %.1f°"
                              " → LOST 时可用 GPS 锚点找回",
                              fit["yaw_deg"], fit["t"][0], fit["t"][1], fit["rms"], fit["n"],
                              int(fit["yaw_sign"]), math.degrees(fit["yaw_bias"]),
                              fit["yaw_rms_deg"])

    def _try_gnss_seed(T_cb):
        """LOST 时：把 GPS 位姿转成 map 系锚点，作为找回初值（仍需配准确认）。"""
        g = state["gnss"]
        if g is None or (time.time() - g["stamp"]) > gnss_max_age:
            return False
        if state["gnss_fit"] is None or state["gnss_seed_left"] <= 0:
            return False
        xy = _gnss_to_map([g["E"], g["N"]])
        if xy is None:
            return False
        fit = state["gnss_fit"]
        # GPS 航向 → map 航向：用学到的约定（sign/bias），不硬编码罗盘/ENU 约定。
        # 航向拟合不可信时退回"只信位置、朝向沿用当前 LIO yaw"，避免瞎转身。
        if fit.get("yaw_trust", False) and fit.get("yaw_n", 0) >= 5:
            yaw_map = fit["yaw_sign"] * g["yaw"] + fit["yaw_bias"]
        elif state["T_cb"] is not None:
            # 航向不可信：只信位置，朝向沿用当前 LIO 推出来的车体朝向
            T_b_cur = compose(state["T"], state["T_cb"])
            yaw_map = math.atan2(T_b_cur[1, 0], T_b_cur[0, 0])
        else:
            yaw_map = fit["yaw_sign"] * g["yaw"] + fit["yaw_bias"]
        T_body = T_from_rt(rot_z(math.degrees(yaw_map)),
                           [float(xy[0]), float(xy[1]), 0.0])
        state["T"] = compose(T_body, t_inverse(T_cb))
        if constrain_3dof:
            state["T"] = project_3dof(state["T"])
        state["T"], state["z_frozen"] = _apply_z(
            state["T"], T_cb, state["z_frozen"],
            ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
        state["gnss_seed_left"] -= 1
        state["first"] = True
        state["first_source"] = "gnss"
        state["reloc_cand"] = []
        state["reloc_tries"] = 0
        state["lost_count"] = 0
        rospy.logwarn("[map_localizer] 用 GPS 真值当锚点找回：map(%.1f,%.1f) yaw=%.0f°"
                      "（GPS 锚点还剩 %d 次）→ 等待配准确认",
                      xy[0], xy[1], math.degrees(yaw_map), state["gnss_seed_left"])
        return True

    def _try_apply_init():
        # T_map_camera_init = T_map_body @ inv(T_camera_init_body)
        if state["pending"] is not None and state["T_cb"] is not None:
            state["T"] = compose(state["pending"], t_inverse(state["T_cb"]))
            if constrain_3dof:
                state["T"] = project_3dof(state["T"])   # 冻结 roll/pitch，只留 x/y/yaw
            # z 不采纳 2D Pose 的 z（RViz 2D Pose 的 z=0，会把车压到地下）；
            # 统一锁到 "当前地面 + 雷达对地高度"，重定位也保持这个高度。
            state["T"], state["z_frozen"] = _apply_z(
                state["T"], state["T_cb"], state["z_frozen"],
                ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
            state["pending"] = None
            state["label"] = "TRACKING"
            rospy.loginfo("[map_localizer] 初始位姿换算完成 -> TRACKING（z_mode=%s，"
                          "机体系 z=%.2f）", z_mode, state["T"][2, 3] + state["T_cb"][2, 3])

    def on_init(msg):
        # RViz 2D Pose Estimate 给的是"机体系在 map 中的位姿"，需用当前 LIO 里程
        # 换算成 T_map_camera_init。里程还没到时先挂起，等 on_odom 再换算。
        R = quat_to_R(msg.pose.pose.orientation)
        t = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z])
        state["pending"] = T_from_rt(R, t)
        state["have"] = True
        state["first"] = True   # 下一帧扫描：重定位窗口 + 先验惩罚 + 连续确认
        state["first_source"] = "init"   # 手动 2D Pose：允许大跳变，不受 max_reloc_jump 限制
        state["reloc_cand"] = []
        state["reloc_tries"] = 0
        # 手动介入 = 人为重置丢失状态：清掉冻结/找回额度，否则状态机可能仍停在冻结
        state["lost_count"] = 0
        state["frozen_since"] = None
        state["recover_left"] = 0
        state["reject_streak"] = 0
        state["label"] = "RELOC" if reloc_confirm > 1 else "TRACKING"
        _try_apply_init()
        send_tf(rospy.Time.now())   # 给完初始位姿立刻更新 TF，RViz 立即看到
        rospy.loginfo("[map_localizer] 收到初始位姿 -> %s（下一帧重定位，确认 %d 次）",
                      state["label"], max(1, reloc_confirm))

    def on_odom(msg):
        R = quat_to_R(msg.pose.pose.orientation)
        t = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                      msg.pose.pose.position.z])
        T = T_from_rt(R, t)
        state["T_cb"] = T
        buf = state["odom_buf"]
        buf.append((msg.header.stamp.to_sec(), T))
        if len(buf) > 200:
            del buf[:len(buf) - 200]
        _try_apply_init()

    def lookup_odom(stamp):
        """取与扫描同一时刻的里程（避免 on_scan 用"最新"odom 导致输出滞后一帧）。

        必须搜全缓冲，不能只看最近 20 条：大地图上配准 + 局部子图构建会让节点落后
        实时 2~2.5s（实测 map_1119_yjh_v4），此时 buf[-20:]（10Hz 下只有 2s）里
        根本没有该扫描对应的里程，旧实现会退回 buf[-1]（"最新里程"），
        于是把 2s 之后的位姿贴上旧时间戳发出去 → 尾部出现 10m 级周期性尖峰
        （tp3/tp5 的 365/370/376 帧，T 一直是对的，错的是配对的 T_cb）。
        超出容差时也只接受"不晚于扫描"的历史里程，绝不拿未来里程顶替。
        """
        buf = state["odom_buf"]
        if not buf:
            return state["T_cb"]
        ts = stamp.to_sec()
        best = min(buf, key=lambda b: abs(b[0] - ts))
        if abs(best[0] - ts) <= odom_max_dt:
            return best[1]
        older = [b for b in buf if b[0] <= ts]
        if older:
            rospy.logwarn_throttle(5.0,
                "[map_localizer] 里程与扫描时间差 %.2fs > %.2fs，退用最近的历史里程"
                "（处理落后于实时）", ts - older[-1][0], odom_max_dt)
            return older[-1][1]
        rospy.logwarn_throttle(5.0,
            "[map_localizer] 里程缓冲里没有早于扫描的样本（时间差 %.2fs），"
            "用最早一条兜底", best[0] - ts)
        return buf[0][1]

    def try_scan_context(pts, T_cb):
        """用 Scan Context 全局检索当前扫描的粗位姿，命中则用层级重定位更新 state["T"]。

        关键（实测得出，别改）：Scan Context 的位置可靠、但**航向不可靠**（列移位量化
        + 自相似，本图实测偏 28°），且 anchor 本身有系统性偏移（map_1119 实测 7.79 m，
        top-20 候选全偏 7~11 m）。旧路线把 SC 位姿直接当 T0、再靠小窗相关匹配修正，
        实测把窗口放大到 ±10 m/±180° 仍全失败（inlier 0.01~0.18）。

        正确做法：SC 只给锚点位置，航向与平移由层级搜索（先定航向、再解平移
        t = anchor − R(yaw)·t_cb）一次收到 inl≈0.99 的粗解，再交 point_to_plane 精配。

        ★ 多候选 + 精配判据（实测得出，别退回单阈值）：
          本场景**正确地点的 SC 距离实测 0.51**，超过旧阈值 0.45；而错误地点
          （同图另一处相似结构）0.547 更接近。任何 SC 绝对距离阈值要么漏掉正确
          地点、要么放进错误地点 —— 单靠 SC 分不开。
          所以 SC 只负责**给出不同地点的候选锚点**（query_candidates，按平面位置
          聚类去重，放宽到 sc_min_dist=0.60），每个候选都做层级重定位 + 精配，
          最终**由精配 inlier 决定采不采**（实测本车图内 0.981 / 图外 0.271，
          out_of_map_inlier 0.55 区分干净）。SC 只是召回，不再是一票否决。
        """
        if sc_db is None or T_cb is None:
            return False
        scan_sensor = transform_pts(t_inverse(T_cb), pts)
        cands = sc_db.query_candidates(
            scan_sensor, topk=sc_topk, min_dist=sc_min_dist,
            merge_dist=sc_merge_dist, max_places=sc_max_places)
        if not cands:
            ranked_best = sc_db.query(scan_sensor, topk=sc_topk,
                                      min_dist=sc_min_dist)[1]
            rospy.logwarn_throttle(3.0,
                "[map_localizer] Scan Context 无锚点候选（最优 dist=%s，阈值 %.2f，扫描 %d 点）",
                "%.3f" % ranked_best if ranked_best is not None else "n/a",
                sc_min_dist, len(pts))
            return False
        pts_use = pts
        if filter_ground and len(pts) > 50:
            sn, _ = estimate_features(pts, k=min(norm_k, len(pts) - 1))
            pts_g = pts[np.abs(sn[:, 2]) < ground_nz_thresh]
            if len(pts_g) >= 50:
                pts_use = pts_g
        # 逐个候选地点做层级重定位 + 精配，按精配 inlier 取最优。
        # 候选只有 1~3 个，实测车机单个约 4.5 s（本机 0.4~1.2 s），可接受；且这是
        # 找回阶段的低频路径，不是 10Hz 主循环。
        # 早退：一旦某个候选的精配 inlier 已 ≥ sc_early_exit_inl，说明已经干净命中，
        # 没必要再跑后面的候选（车机上每多跑一个约 +4.5 s）。
        # 实测图内正确候选通常排第 1（sc_dist 最小），绝大多数情况只跑 1 个。
        best = None
        for k, (T_cand, sc_d) in enumerate(cands):
            anchor = T_cand[:3, 3].copy()
            T_coarse, inl_coarse = hierarchical_reloc(
                pts_use, tree, anchor_pos=anchor, t_cb=T_cb[:3, 3],
                xy_r=reloc_xy, xy_step=reloc_xy_step, z_r=reloc_z, z_step=reloc_z_step,
                yaw_step=reloc_yaw_step, n_coarse=reloc_n_coarse,
                xy_step3=reloc_xy_step3, z_step3=reloc_z_step3,
                yaw_step3=reloc_yaw_step3, n_coarse3=reloc_n_coarse3,
                gate1=0.5, gate2=0.4, workers=reloc_workers,
                log=None)
            T_fine, inl_fine, rms_fine = multiscale_refine(
                T_coarse, pts_use, map_pts, map_normals, tree,
                fine_dist=(1.5, 0.8, 0.4, 0.2), gate=0.4, iters=30)
            rospy.loginfo("[map_localizer] SC 候选#%d sc_dist=%.3f anchor=(%.1f,%.1f) "
                          "→ 粗配 inl=%.3f 精配 inl=%.3f rms=%.3f",
                          k + 1, sc_d, anchor[0], anchor[1],
                          inl_coarse, inl_fine, rms_fine)
            if np.isfinite(inl_fine) and (best is None or inl_fine > best[0]):
                best = (inl_fine, T_fine, rms_fine, sc_d, k, inl_coarse)
                if inl_fine >= sc_early_exit_inl:
                    break
        if best is None:
            return False
        inl_fine, T_fine, rms_fine, sc_d, k, inl_coarse = best
        # 精配 inlier 门控：低于 out_of_map_inlier 视为"图上没有对应结构"，
        # 不能拿低分位姿当初值（否则把车锚到错误地点，比 LOST 更危险）。
        # 注意：主循环后面还有一套 out_of_map/LOST 状态机在跟踪期用同一阈值，
        # 这里只是"准入"，不改变跟踪期语义。
        if inl_fine < out_of_map_inlier:
            rospy.logwarn("[map_localizer] SC 候选全部精配不过门（best 精配 inl=%.3f < %.2f，"
                          "sc_dist=%.3f）→ 判图上无对应，保持未定位",
                          inl_fine, out_of_map_inlier, sc_d)
            return False
        state["T"] = T_fine
        rospy.loginfo("[map_localizer] Scan Context 命中（候选#%d/%d，sc_dist=%.3f）"
                      " → 层级重定位 inl=%.3f→%.3f rms=%.3f，接受",
                      k + 1, len(cands), sc_d, inl_coarse, inl_fine, rms_fine)
        return True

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

    def try_reloc(pts, T_cb):
        if not global_reloc_enable:
            return False
        if reloc_method == "open3d":
            return try_global_reloc(pts)
        return try_scan_context(pts, T_cb)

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
        T_cb = lookup_odom(msg.header.stamp)
        # LIO 自身合理性检查（详见 odom_sanity 的 docstring）：
        #   roll/pitch 越界 → 硬失败，停止配准（姿态崩了，配准无意义）
        #   z 越界        → 软警告，照常配准（3-DOF 里 xy/yaw 不依赖 z；
        #                   实测 LIO z 漂到 -60m 时 xy 定位误差仍 0.06m）
        # 这样才不会把"LIO 发散但 xy 仍可用"的整段白白判成失败。
        if odom_sanity_enable:
            ok, why, z_suspect = odom_sanity(T_cb, odom_sanity_abs_z, odom_sanity_rp_deg)
            if z_suspect and not state["odom_bad"]:
                rospy.logwarn_throttle(10.0,
                    "[map_localizer] LIO z 已发散（%s）→ 置信度下降；"
                    "3-DOF 定位仍可用，z 由 z_mode=%s 接管", why, z_mode if state["have"] else "-")
            if not ok and state["have"]:
                if not state["odom_bad"]:
                    rospy.logerr("[map_localizer] LIO 姿态不可用（%s）→ 停止配准，"
                                 "等 LIO 恢复（当前位姿不可信）", why)
                state["odom_bad"] = True
                state["odom_bad_reason"] = why
                state["label"] = "LIO_BAD"
                state["health"] = False
                state["lost_count"] += 1
                # 冻结 LOST 状态机：LIO 坏的时候不该继续消耗"找回额度"，也不该把
                # LIO 坏的时长算成"已冻结时长"（否则 LIO 一恢复就立刻拿坏里程去
                # 大窗口找回）。这里清干净，LIO 恢复后从"LOST → 冻结"重新开始计时。
                state["first"] = False
                state["first_source"] = None
                state["reloc_cand"] = []
                state["reloc_tries"] = 0
                state["recover_left"] = 0
                state["frozen_since"] = None
                publish(msg.header.stamp, pts, T_cb)
                return
            elif not ok:
                # 还没有初值时也不该拿坏里程去做全局重定位
                rospy.logwarn_throttle(5.0, "[map_localizer] LIO 姿态不可用（%s），等其恢复", why)
                return
            elif state["odom_bad"]:
                rospy.logwarn("[map_localizer] LIO 姿态恢复（%s）→ 重新尝试配准",
                              state["odom_bad_reason"] or "ok")
                state["odom_bad"] = False
                state["odom_bad_reason"] = ""
        # 每帧按 z_mode 处理 z：anchor 保持 T_z；plane 令机体系 z 恒为 plane_z；
        # ground 令 z=地面+雷达高度。plane/anchor 都能屏蔽 LIO 的 z 漂移。
        state["T"], state["z_frozen"] = _apply_z(
            state["T"], T_cb, state["z_frozen"],
            ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
        pts_full = pts   # Scan Context 用完整降采样扫描（描述子对密度敏感，别子采样）
        # 没有初始位姿：先试全局重定位（Scan Context 或 FPFH+RANSAC，无需手动 2D Pose）
        if not state["have"]:
            if T_cb is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 等 LIO 里程（准备全局重定位）...")
                return
            if not global_reloc_enable:
                rospy.logwarn_throttle(3.0, "[map_localizer] 全局重定位已关闭，等 2D Pose Estimate 给初值")
                return
            if reloc_method == "scan_context" and sc_db is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 无 Scan Context 库，等 2D Pose Estimate 给初值")
                return
            if reloc_method == "open3d" and global_tgt_fpfh is None:
                rospy.logwarn_throttle(3.0, "[map_localizer] 全局配准未就绪，等 2D Pose Estimate 给初值")
                return
            if try_reloc(pts_full, T_cb):
                state["have"] = True
                state["first"] = True
                state["first_source"] = "auto"
                state["reloc_cand"] = []
                state["reloc_tries"] = 0
                state["label"] = "RELOC" if reloc_confirm > 1 else "TRACKING"
                send_tf(rospy.Time.now())
                rospy.loginfo("[map_localizer] 全局重定位成功，无需手动 2D Pose")
            else:
                rospy.logwarn_throttle(3.0, "[map_localizer] 全局重定位未命中，等 2D Pose Estimate 给初值")
                return
        # 降频解耦：LIO 以 10Hz 连续提供位姿（主输出），地图配准只按 match_hz 做
        # 慢速纠偏——机器狗同款架构，延迟从此只取决于 LIO 而不是配准
        now = msg.header.stamp.to_sec()
        if state["last_match"] is None or now - state["last_match"] >= 1.0 / match_hz:
            state["last_match"] = now
            # ---- LOST 统一状态机（本仓库新增）----
            # 之前冻结/找回逻辑写在"KF 门控拒绝"分支里，而 LIO 跳变时实际走的是
            # "inlier < lost_inlier" 分支（误差远大于跟踪窗口 → inlier 只有 0.1~0.2），
            # 那段代码永远执行不到 → lost_count 只增不减、永久 LOST；而且冻结期间仍然
            # 每周期照常配准，坏观测会把 T 一点点拖走（实测误差从 8m 涨到 22m）。
            # 现在放在配准周期最前面，与后面走哪一支无关：
            #   冻结期：完全跳过配准（省 CPU，也防止 T 被坏观测污染）
            #   冻结满 recover_after_s 秒：自动开一次 recover_range_m 大窗口找回
            if (not state["first"] and state["recover_left"] <= 0
                    and state["lost_count"] >= lost_freeze_after):
                # GPS 真值优先：有 map↔ENU 变换且 GPS 新鲜时，直接用 GPS 位姿做找回锚点，
                # 不必等冻结 recover_after_s（GPS 能立刻把车放回图上正确位置附近）。
                # 仍要配准"连续确认"才采纳，GPS 只当锚点，不当最终位姿。
                seeded = False
                if gnss_enable and state["gnss_fit"] is not None:
                    seeded = _try_gnss_seed(T_cb)
                if seeded:
                    publish(msg.header.stamp, pts, T_cb)
                    return
                if state["frozen_since"] is None:
                    state["frozen_since"] = now
                    # 刚进入冻结：重置 GPS 锚点额度，否则 gnss_seed_left 初值 0、
                    # 只在 _try_gnss_seed 里自减、从不重置 → GPS 找回永远触发不了。
                    state["gnss_seed_left"] = gnss_seed_tries
                frozen_for = now - state["frozen_since"]
                if recover_after_s > 0.0 and frozen_for >= recover_after_s:
                    state["recover_left"] = max(1, recover_max_step)
                    state["first"] = True
                    state["first_source"] = "recover"
                    state["reloc_cand"] = []
                    state["reloc_tries"] = 0
                    state["reject_streak"] = 0
                    state["lost_count"] = 0
                    state["frozen_since"] = None
                    rospy.logwarn("[map_localizer] 已冻结 %.1fs → 启动找回"
                                  "（±%.1fm 相关匹配，最多 %d 个周期）",
                                  frozen_for, recover_range_m, max(1, recover_max_step))
                else:
                    state["label"] = "LOST"
                    state["health"] = False
                    rospy.logwarn_throttle(5.0,
                        "[map_localizer] LOST 冻结中（已 %.1fs，%.0fs 后自动找回）",
                        frozen_for, max(0.0, recover_after_s - frozen_for))
                    publish(msg.header.stamp, pts, T_cb)
                    return
            # 局部子图匹配（核心）：只取当前预测位姿附近 local_radius 内的全局点做配准，
            # 从根本上杜绝"大范围长距离跳变"——配准只能在附近做微调。
            local_pts, local_normals, local_tree = map_pts, map_normals, tree
            if T_cb is not None:
                pose_pred = compose(state["T"], T_cb)
                lidx = tree.query_ball_point(pose_pred[:3, 3], local_radius)
                if len(lidx) >= 200:
                    local_pts = map_pts[lidx]
                    local_normals = map_normals[lidx]
                    local_tree = cKDTree(local_pts)
                # 本匹配周期内的 IMU 运动量（用于门控修正：几乎没动就冻结修正，只信 IMU）
                if state["match_T_cb"] is not None:
                    d = t_inverse(state["match_T_cb"]) @ T_cb
                    state["motion"] = np.linalg.norm(d[:3, 3])
                else:
                    state["motion"] = 1e9
                state["match_T_cb"] = T_cb
            # 连续 LOST 超阈值 + IMU 在动：才做全局重定位找回（静止时不跳，只信 IMU）
            # 用 lost_reloc_enable 显式开关，不再靠 lost_sc_thresh=99999 这种魔数
            if lost_reloc_enable and state["lost_count"] >= lost_sc_thresh \
                    and state["motion"] >= motion_gate:
                if try_reloc(pts_full, T_cb):
                    state["lost_count"] = 0
                    state["first"] = True   # 让下一轮走"重定位确认"
                    state["first_source"] = "auto"
                    state["reloc_cand"] = []
                    state["reloc_tries"] = 0
            # 扫描地面过滤：只在配准周期做。原来放在 10Hz 的 on_scan 里，
            # 3.3k 点 estimate_features 约 0.076s/帧，占掉大半个核。
            pts_match = pts
            if filter_ground and len(pts) > 50:
                sn, _ = estimate_features(pts, k=min(norm_k, len(pts) - 1))
                pts_match = pts[np.abs(sn[:, 2]) < ground_nz_thresh]
                if len(pts_match) < 50:
                    pts_match = pts
            if len(pts_match) > 10000:                  # 极端大扫描才截断，固定截断避免随机性
                pts_match = pts_match[:10000]
            # 先验惩罚权重按"等效点数"给：score 是对 ≤400 个点求和，别用绝对值写死
            # 找回阶段要主动跳开旧位姿，先验惩罚会反向抑制正确的远距离解 → 置 0
            prior_weight = corr_prior * min(len(pts_match), 400)
            if state["recover_left"] > 0:
                prior_weight = 0.0
            score = score0 = 0.0
            try:
                # yaw 搜索只在首帧/重定位时做（初值可能差），跟踪阶段关掉避免抖动
                yaw_search = (yaw_search_step, yaw_search_range) if state["first"] else None
                if matcher == "correlative":
                    # 首帧/重定位用大窗口全局搜（能纠正手动改的几米误差），跟踪用小窗口
                    if state["first"]:
                        if state["recover_left"] > 0:
                            # 找回阶段：窗口比常规重定位更大，覆盖 LIO 世界系跳变。
                            # 步长用 recover_step（默认 1.0）而不是 1.5：实测
                            # h=1.5 时种子偏差中位 0.53 m，已逼近点对面精配盆地
                            # (~1 m)，1 m 偏移就有 25% 失败；降到 1.0 后是 6%，
                            # 候选数 552->992、耗时 27->41 ms。找回是低频事件
                            # （冻结 8 s 才触发一次），这点成本可以接受。
                            cr = recover_range_m
                            cs = min(recover_step, recover_range_m / 4.0)
                            # 找回阶段的 yaw 窗口要收窄：T_map_camera_init 近似常量，
                            # LIO 世界系跳变（本仓库设计的典型场景）是纯刚性平移，
                            # 真正该改的只有 T 的平移，yaw 只该有配准残差。
                            # 这里放宽到 ±15° 会让搜索先跳到"朝向错开"的伪极小上。
                            cyr, cys = recover_yaw_range, corr_reloc_yaw_step
                            # 找回阶段把 z 也搜（§17）：LIO 世界系跳变同样体现在 z 上，
                            # 而 constrain_3dof 下精配锁 z，不搜就永远修不回来。
                            czr, czs = recover_z_range, recover_z_step
                            y2 = None
                        else:
                            cr, cs = corr_reloc_range, corr_reloc_step
                            cyr, cys = corr_reloc_yaw_range, corr_reloc_yaw_step
                            # reloc: yaw 走两级网格（粗 7.5° 定峰 → 细 1.25° 落盆）
                            y2 = (corr_reloc_yaw2_range, corr_reloc_yaw2_step,
                                  corr_reloc_yaw2_trans)
                            czr, czs = 0.0, recover_z_step
                    else:
                        cr, cs = corr_range, corr_step
                        cyr, cys = corr_yaw_range, corr_yaw_step
                        czr, czs = 0.0, recover_z_step
                        y2 = None
                    # 精配自由度：
                    # - 常规跟踪：按 constrain_3dof（3-DOF 锁 z）。
                    # - 找回阶段：只解平移 (3,4)，yaw 交给相关搜索——点对面精配里 yaw 自由，
                    #   长直走廊上能滑走几十度而不掉 inlier。
                    # - refine 模式（z_mode=refine）：额外放开 z（含 5）。让精配自己把
                    #   T_map_cinit.z 的 ±0.8 m 抖动修掉；实测 base>0.12 从 21%→7%
                    #   （a5_z_fix.py，92 帧；33 帧变好 / 1 帧变差，几乎不动 xy）。
                    _fine_dof = ((3, 4) if (state["recover_left"] > 0 and constrain_3dof)
                                 else None)
                    if (z_mode == "refine" and constrain_3dof
                            and state["recover_left"] <= 0):
                        _fine_dof = (2, 3, 4, 5)
                    T_new, inlier, rms, score, score0 = correlative_multiscale_align(
                        pts_match, local_pts, local_normals, local_tree, state["T"],
                        corr=(cr, cs), corr_yaw=(cyr, cys),
                        fine=(fine_dist, 30), constrain_3dof=constrain_3dof,
                        prior_weight=prior_weight,
                        # 找回阶段要允许"搜索解优于旧初值"直接胜出，关掉"偏好初值"
                        prefer_init=(state["first"] and state["recover_left"] <= 0),
                        init_margin=reloc_init_margin,
                        fine_dof=_fine_dof, z_range_m=czr, z_step_m=czs,
                        corr_yaw2=y2)
                    state["score"], state["score0"] = score, score0
                elif matcher == "open3d":
                    T_new, inlier, rms = open3d_multiscale_align(
                        pts_match, local_pts, local_normals, local_tree, state["T"],
                        coarse=(coarse_dist, 15), fine=(fine_dist, 50),
                        yaw_search=yaw_search,
                        constrain_3dof=constrain_3dof, method=open3d_method)
                else:
                    T_new, inlier, rms = multiscale_align(
                        pts_match, local_pts, local_normals, local_tree, state["T"],
                        coarse=(coarse_dist, 15), fine=(fine_dist, 30),
                        yaw_search=yaw_search,
                        constrain_3dof=constrain_3dof)
            except Exception as e:
                rospy.logerr_throttle(5.0, "[map_localizer] 配准异常：%s", e)
                T_new, inlier, rms = state["T"], 0.0, 1e9   # 当 LOST 处理，不崩回调
            state["inlier"], state["rms"] = inlier, rms
            # ---- 可匹配性门控（红线）----
            # 跟踪阶段精配 inlier 跌破可匹配阈值：扫描与先验地图已无可靠对应关系
            # （车在意料外的区域 / 场景剧变）。此时**绝不能**把 T_new 当有效位姿
            # 更新并发出去——场地外伪匹配 inlier 可达 0.29，旧 lost_inlier=0.2 拦不住。
            # 处理：冻结 T（不采纳 T_new），标 OUT_OF_MAP，计入 lost_count 以触发
            # 找回/冻结。首帧重定位阶段（state["first"]）不走此门控：低 inlier
            # 只是"还没搜到"，由下面的重定位逻辑继续尝试。
            # 静止保护优先于 OUT_OF_MAP 门控（抖动根因修复）：
            # 旧顺序是「inlier < out_of_map_inlier → 直接 return」，而静止冻结逻辑
            # 在后面（elif use_filter 分支），所以车停着、inlier 偶尔跌破阈值时，
            # 门控抢先 return，静止保护完全失效 → 看板轨迹一下有一下没、判 OUT_OF_MAP。
            # 正确顺序：车几乎没动（motion < motion_gate）、且已经有可信位姿（last_good）、
            # 且静止未超 motion_gate_max_still 时，低 inlier 只说明「这一帧没配好」，
            # 不是「出图」。此时冻结 T、标 DEGRADED、照常发布上一可信位姿。
            # 只有在动、或从未有过可信位姿、或静止超上限时，才允许走下面的 OUT_OF_MAP 判据。
            still_now = state["motion"] < motion_gate
            pose_trusted = state["last_good"] is not None
            still_long_now = (still_now and state["still_since"] is not None
                              and (now - state["still_since"]) >= motion_gate_max_still)
            if (not state["first"]) and inlier < out_of_map_inlier \
                    and still_now and pose_trusted and not still_long_now:
                if state["still_since"] is None:
                    state["still_since"] = now
                state["label"] = "DEGRADED"
                state["health"] = False
                rospy.logwarn_throttle(2.0,
                    "[map_localizer] 静止低 inlier %.2f < %.2f：判 DEGRADED 冻结 T，"
                    "仍发上一可信位姿（不判 OUT_OF_MAP，避免停车抖动）",
                    inlier, out_of_map_inlier)
                publish(msg.header.stamp, pts, T_cb)
                return
            if (not state["first"]) and inlier < out_of_map_inlier:
                state["label"] = "OUT_OF_MAP"
                state["lost_count"] += 1
                state["health"] = False
                rospy.logwarn_throttle(2.0,
                    "[map_localizer] OUT_OF_MAP：精配 inlier %.2f < 可匹配阈值 %.2f，"
                    "冻结 T（%.1f,%.1f），不发布位姿", inlier, out_of_map_inlier,
                    state["T"][0, 3], state["T"][1, 3])
                publish(msg.header.stamp, pts, T_cb)
                return
            if inlier < lost_inlier or rms > max_rms:
                state["label"] = "LOST"
                state["lost_count"] += 1
                if state["first"]:
                    # 重定位阶段没配好：继续等，不要盲信一个坏结果
                    state["reloc_tries"] += 1
                    if state["recover_left"] > 0:
                        state["recover_left"] -= 1
                        if state["recover_left"] <= 0:
                            # 找回额度用完 → 回到"冻结等人工/GPS"，不再空耗 CPU
                            state["first"] = False
                            state["first_source"] = None
                            state["reloc_cand"] = []
                            state["reloc_tries"] = 0
                            state["frozen_since"] = now
                            state["lost_count"] = max(1, lost_freeze_after)
                            state["gnss_seed_left"] = gnss_seed_tries  # 回冻结→重置 GPS 锚点额度
                            rospy.logwarn("[map_localizer] 找回 %d 个周期仍未命中"
                                          "（inlier %.2f）→ 回到冻结，等 2D Pose/GPS",
                                          max(1, recover_max_step), inlier)
                        else:
                            rospy.loginfo_throttle(2.0,
                                "[map_localizer] 找回中（剩 %d 次额度，inlier %.2f）",
                                state["recover_left"], inlier)
                    elif state["reloc_tries"] >= max(1, reloc_max_tries):
                        state["reloc_tries"] = 0
                        state["reloc_cand"] = []
                        rospy.logwarn_throttle(3.0,
                            "[map_localizer] 重定位连续 %d 次未命中（inlier %.2f），继续等待",
                            max(1, reloc_max_tries), inlier)
            elif state["first"]:
                # 首帧/重定位不无条件采纳：要求连续 reloc_confirm 次一致，再取中位提交。
                # 自相似场景里单次搜索可能以微弱优势锁到 5m 外的伪极小（实测发生过）。
                cand = state["reloc_cand"]
                cand.append(T_new)
                if len(cand) > max(1, reloc_confirm):
                    cand.pop(0)
                need = max(1, reloc_confirm)
                if len(cand) >= need and _cands_agree(cand, reloc_consist_dist, reloc_consist_deg):
                    T_commit = _median_pose(cand) if len(cand) > 1 else T_new
                    T_commit, state["z_frozen"] = _apply_z(
                        T_commit, T_cb, state["z_frozen"],
                        ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
                    # 3-DOF 约束下 z 不是配准自由度；plane 模式里 T_z 只是 -T_cb.z 的镜像，
                    # 用 3D 距离会把 LIO 的 z 抖动误判成"重定位跳太远"→ 改用 xy + yaw。
                    dxy, dyaw = _jump_of(state["T"], T_commit)
                    if (state.get("first_source") in ("auto", "recover")
                            and state.get("T_valid")
                            and (dxy > max_reloc_jump or dyaw > max_reloc_jump_yaw)):
                        # 自动重定位想把 T 拉走太远：拒绝并冻结 T，保持 LOST。
                        # 手动 2D Pose（first_source=init）不受这个限制。
                        state["first"] = False
                        state["first_source"] = None
                        state["reloc_cand"] = []
                        state["reloc_tries"] = 0
                        state["recover_left"] = 0     # 找回也算用掉额度，回到冻结
                        state["frozen_since"] = now
                        state["gnss_seed_left"] = gnss_seed_tries  # 回冻结→重置 GPS 锚点额度
                        state["label"] = "LOST"
                        state["lost_count"] = max(state["lost_count"] + 1,
                                                  lost_freeze_after)
                        state["health"] = False
                        rospy.logwarn_throttle(2.0,
                            "[map_localizer] 自动重定位 T 跳变 %.1fm/%.1f° > %.1fm/%.1f°，"
                            "拒绝并冻结 T", dxy, dyaw, max_reloc_jump, max_reloc_jump_yaw)
                    else:
                        state["T"] = T_commit
                        state["T_valid"] = True
                        state["first_source"] = None
                        if use_filter:
                            state["kf"] = PoseFilter3DOF(
                                [T_commit[0, 3], T_commit[1, 3], math.degrees(yaw_of(T_commit))])
                        state["first"] = False
                        state["lost_count"] = 0
                        state["reloc_tries"] = 0
                        state["reloc_cand"] = []
                        state["frozen_since"] = None
                        if state["recover_left"] > 0:
                            rospy.loginfo("[map_localizer] 找回成功（剩余 %d 次额度清零）",
                                          state["recover_left"])
                        state["recover_left"] = 0
                        state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                            else "DEGRADED"
                        rospy.loginfo("[map_localizer] 重定位确认 %d/%d -> %s（inlier %.2f, rms %.3f）",
                                      len(cand), need, state["label"], inlier, rms)
                else:
                    state["reloc_tries"] += 1
                    state["label"] = "RELOC"
                    rospy.loginfo_throttle(1.0,
                        "[map_localizer] 重定位确认中 %d/%d（候选 T=(%.1f,%.1f)）",
                        len(cand), need, T_new[0, 3], T_new[1, 3])
                    if state["reloc_tries"] >= max(1, reloc_max_tries) and cand:
                        # 兜底：一直不一致时用最近一次候选，避免永远卡在 RELOC。
                        # 但"候选彼此不一致"本身说明搜索在自相似区域反复摆动，
                        # 这时无条件采纳等于随机猜（实测把 T 从 y=0.2 拖到 2.6）。
                        # 所以兜底也必须过同样的门槛：观测达标 + 跳变在 max_reloc_jump 内。
                        T_commit = cand[-1]
                        T_commit, state["z_frozen"] = _apply_z(
                            T_commit, T_cb, state["z_frozen"],
                            ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
                        dxy, dyaw = _jump_of(state["T"], T_commit)
                        jump_bad = (state.get("T_valid")
                                    and (dxy > max_reloc_jump or dyaw > max_reloc_jump_yaw))
                        if jump_bad or inlier < lost_inlier or rms > max_rms:
                            # 兜底也不可信：放弃这次重定位，原地保持，等下一轮或人工 2D Pose。
                            # 注意不要累加 lost_count：重定位失败不是因为"看丢了"，
                            # 累加会凑够 lost_freeze_after 触发冻结，把可恢复的情形冻死。
                            state["first"] = False
                            state["first_source"] = None
                            state["reloc_cand"] = []
                            state["reloc_tries"] = 0
                            state["label"] = "DEGRADED"
                            state["reject_streak"] = 0
                            rospy.logwarn_throttle(2.0,
                                "[map_localizer] 重定位候选始终不一致（%d 次）且兜底不可信"
                                "（跳变 %.1fm/%.1f°，inlier %.2f，rms %.3f）→ 放弃，保持原地",
                                max(1, reloc_max_tries), dxy, dyaw, inlier, rms)
                        else:
                            state["T"] = T_commit
                            state["T_valid"] = True
                            if use_filter:
                                state["kf"] = PoseFilter3DOF(
                                    [T_commit[0, 3], T_commit[1, 3],
                                     math.degrees(yaw_of(T_commit))])
                            state["first"] = False
                            state["first_source"] = None
                            state["lost_count"] = 0
                            state["reject_streak"] = 0
                            state["reloc_tries"] = 0
                            state["reloc_cand"] = []
                            state["frozen_since"] = None
                            state["recover_left"] = 0
                            state["label"] = "DEGRADED"
                            rospy.logwarn_throttle(2.0,
                                "[map_localizer] 重定位候选始终不一致（%d 次），采用最近一次，"
                                "标记 DEGRADED", max(1, reloc_max_tries))
            elif use_filter:
                # IMU 运动门控：几乎没动时冻结修正（只信 IMU），车辆静止则位姿静止不动。
                # 但加时间上限：长时间静止后仍允许纠偏，避免"停着不动 → 永远不修正"。
                still = state["motion"] < motion_gate
                if still:
                    if state["still_since"] is None:
                        state["still_since"] = now
                    still_long = (now - state["still_since"]) >= motion_gate_max_still
                else:
                    state["still_since"] = None
                    still_long = False
                if still and not still_long:
                    # 注意：这里只在"配准结果本身是好的"时才把 lost_count 清零。
                    # 旧逻辑无条件清零，导致"停车 + 已丢失"时 LOST 计数每周期被抹掉，
                    # 恢复逻辑永远触发不了（实测正是这条掩盖了永久 LOST）。
                    if inlier >= good_inlier and rms < max_rms:
                        state["lost_count"] = 0
                        state["frozen_since"] = None
                        state["recover_left"] = 0
                    else:
                        state["lost_count"] += 1
                    state["reject_streak"] = 0
                    state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                        else "LOST"
                    rospy.loginfo_throttle(2.0,
                        "[map_localizer] IMU 静止（motion %.3f m）→ 冻结修正，位姿不动"
                        "（inlier %.2f）", state["motion"], inlier)
                else:
                    if still_long:
                        rospy.loginfo_throttle(2.0,
                            "[map_localizer] 静止已超 %.0fs（motion %.3f m）→ 仍允许纠偏",
                            motion_gate_max_still, state["motion"])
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
                        z_now = state["z_frozen"] if state["z_frozen"] is not None else 0.0
                        # refine 模式：KF 只更新 xy/yaw，但 z 交给"锁偏置 + 精配修正"，
                        # 用精配算出的 T_new.z 作为修正候选（_apply_z 会按 refine_z_max 门控）。
                        if z_mode == "refine":
                            z_now = float(T_new[2, 3])
                        state["T"] = T_from_rt(rot_z(x[2]), [x[0], x[1], z_now])
                        state["T"], state["z_frozen"] = _apply_z(
                            state["T"], T_cb, state["z_frozen"],
                            ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
                        state["lost_count"] = 0
                        state["reject_streak"] = 0
                        state["label"] = "TRACKING" if (inlier >= good_inlier and rms < max_rms) \
                            else "DEGRADED"
                    else:
                        # 门控拒绝 = 配准修正量超过滤波器 3σ。走到这里的前提是
                        # inlier/rms 已通过 LOST 判据（lost_inlier / max_rms），也就是
                        # "扫描在当前 T 附近与地图匹配良好"，只是修正量与滤波器预测不符。
                        # 所以不能累加 lost_count（拒绝≠丢失），也不该切大窗口重定位：
                        # 实测自相似走廊里 ±corr_reloc_range(5m) 窗口在弱约束方向上
                        # 完全没有定位能力，会锁到 y 偏 8.7m 的伪极小（inlier 0.53 照样"通过"
                        # 连续确认），比拒绝前差得多。
                        # 真正的原因是滤波器滞后于 LIO 漂移（Q 相对 R 太小），
                        # 正确做法是放大 P 让门限自适应当前的漂移量级（soften），
                        # 下一帧就能吸收修正、把滞后补回来。
                        # 真正的 LIO 世界系跳变会让 inlier 掉到 lost_inlier 以下，
                        # 走的是上面的 LOST→冻结→找回链路，与此无关。
                        state["kf"].soften()
                        state["reject_streak"] += 1
                        state["label"] = "DEGRADED"
                        nu_trans = float(np.linalg.norm(T_new[:2, 3] - state["T"][:2, 3]))
                        rospy.loginfo_throttle(2.0,
                            "[map_localizer] 门控拒绝：马氏 %.1f（超阈值 %.0f），修正量 %.2fm "
                            "→ 放大滤波器不确定度后保持原地（累计 %d，inlier %.2f，rms %.3f）",
                            state["kf"].mahalanobis, state["kf"].gate, nu_trans,
                            state["reject_streak"], inlier, rms)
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
        publish(msg.header.stamp, pts, T_cb)

    def _deadreckon(stamp, T_cb):
        """用"上次好位姿 + 当前 LIO 里程"外推一个位姿，供轨迹在短时失配时不断线。

        语义：state["last_good"] 是 T_map_camera_init（近常量），T_cb 是当前
        T_camera_init_body。车身位姿 = T_map_camera_init @ T_camera_init_body。
        失配期只需用"冻结的 T_map_camera_init + 当前 LIO 里程"，就得到里程外推的
        车身位姿——LIO 6 s 内漂移厘米级，足够让轨迹连续；超时/无基准则不发
        （宁可不画，也不画远景）。明确发到 /localization/pose_deadreckon，
        **不冒充** /localization/pose（那里仍只在真匹配时发）。
        """
        if not pose_extrapolate:
            return
        T_good = state["last_good"]
        if T_good is None or T_cb is None:
            return
        age = time.time() - (state["last_good_ts"] or 0.0)
        if age > extrapolate_max_s:
            return
        # 注意：不要再乘 inv(T_cb_good)，更不要二次 compose(T_cb)——那会把位移放大成两倍。
        T_body = compose(T_good, T_cb)
        if project_output_3dof:
            T_body = project_3dof(T_body)
        ps = PoseWithCovarianceStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = map_frame
        ps.pose.pose.position = Point(T_body[0, 3], T_body[1, 3], T_body[2, 3])
        ps.pose.pose.orientation = R_to_quat_msg(T_body[:3, :3])
        # 协方差随外推时长放大，下游若用也能看出"这是推算不是观测"
        v = 0.25 + 0.5 * age * age
        ps.pose.covariance = [v, 0, 0, 0, 0, 0] + [0.0] * 35
        pub_pose_dr.publish(ps)

    def publish(stamp, scan_pts, T_cb=None):
        T_cb_use = T_cb if T_cb is not None else state["T_cb"]
        # 发布前再按 z_mode 处理一次 z，保证 pose/marker/TF 一致
        state["T"], state["z_frozen"] = _apply_z(
            state["T"], T_cb_use, state["z_frozen"],
            ground_grid, sensor_height, z_mode, map_sensor_z, plane_z, refine_z_max)
        # OUT_OF_MAP / LOST / LIO_BAD：T 已冻结或不可信。按红线**不输出位姿**
        # （pose/marker/path 全停），只保留 status/health（明确报状态）+ 用冻结 T
        # 发的 TF（值不跳变，LIO 下游仍可用）+ 对齐点云（可视化能看到"扫描对不上"）。
        # RELOC/DEGRADED 仍在收敛或处于可匹配但边缘区，照常发布。
        emit_pose = state["label"] not in ("OUT_OF_MAP", "LOST", "LIO_BAD", "INIT")
        if emit_pose:
            # 记下"最后一次可信位姿 + 对应 LIO 里程"，供短时失配时推算轨迹
            state["last_good"] = state["T"].copy()
            state["last_good_T_cb"] = T_cb_use.copy() if T_cb_use is not None else None
            state["last_good_ts"] = time.time()
        elif state["label"] in ("OUT_OF_MAP", "LOST"):
            # 短时失配：外推一条轨迹点让看板不断线（明确发 deadreckon，不冒充可信位姿）
            _deadreckon(stamp, T_cb_use)
        send_tf(stamp)
        T = state["T"]
        T_body = compose(T, T_cb_use) if T_cb_use is not None else T
        if project_output_3dof:
            T_body = project_3dof(T_body)

        ps = PoseWithCovarianceStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = map_frame
        if emit_pose:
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
        rospy.loginfo_throttle(3.0, "[map_localizer] 发布扫描 %d 点 @ map(%.1f,%.1f)",
                               len(aligned), T[0, 3], T[1, 3])
        health = bool(state["label"] == "TRACKING" and state["lost_count"] == 0
                      and not state["odom_bad"])
        state["health"] = health
        pub_health.publish(Bool(data=health))
        pub_status.publish(String(json.dumps(
            {"state": state["label"], "ready": bool(state["ready"]),
             "health": health,
             "pose_valid": bool(emit_pose),
             "extrapolating": bool(state["label"] in ("OUT_OF_MAP", "LOST")
                                   and pose_extrapolate
                                   and state["last_good"] is not None
                                   and (time.time() - (state["last_good_ts"] or 0.0))
                                   <= extrapolate_max_s),
             "gnss_fit": ({"n": state["gnss_fit"]["n"],
                           "rms": round(state["gnss_fit"]["rms"], 2),
                           "yaw": round(state["gnss_fit"]["yaw_deg"], 1)}
                          if state["gnss_fit"] is not None else None),
             "inlier": round(state["inlier"], 3), "rms": round(state["rms"], 3),
             "motion": round(state["motion"], 2), "lost": state["lost_count"],
             "z": round(T_body[2, 3], 2),
             "odom_bad": bool(state["odom_bad"]),
             "odom_bad_reason": state["odom_bad_reason"],
             "recover_left": int(state["recover_left"]),
             "score": round(state["score"], 1), "score0": round(state["score0"], 1)})))
        T_pos = compose(state["T"], T_cb_use) if T_cb_use is not None else state["T"]
        rospy.loginfo_throttle(1.0, "[map_localizer] %s (inlier %.2f, rms %.3f m) @ map(%.1f,%.1f, z=%.2f)",
                               state["label"], state["inlier"], state["rms"],
                               T_pos[0, 3], T_pos[1, 3], T_pos[2, 3])

    rospy.Subscriber("/initialpose", PoseWithCovarianceStamped, on_init)
    rospy.Subscriber(odom_topic, Odometry, on_odom)
    rospy.Subscriber(scan_topic, PointCloud2, on_scan)
    if gnss_enable:
        rospy.Subscriber(gnss_topic, Odometry, on_gnss, queue_size=10)
        rospy.Timer(rospy.Duration(1.0), lambda _e: _gnss_learn())
        rospy.loginfo("[map_localizer] GPS 真值观测已接入：%s（学 map↔ENU 后作 LOST 找回锚点）",
                      gnss_topic)
    # 地图/法向/KD-tree/FPFH 全部就绪后再发 latched ready：回放脚本靠它做握手，
    # 避免"回放已经开始 16s、定位节点还在加载地图"的启动竞态（会丢前 80 帧）。
    state["ready"] = True
    pub_ready.publish(Bool(data=True))
    rospy.loginfo("[map_localizer] 就绪：scan=%s odom=%s map=%s voxel=%.2f alpha=%.2f "
                  "lost_reloc=%s global_reloc=%s reloc_confirm=%d "
                  "recover=%.0fs/±%.0fm/≤%d次 odom_sanity=%s(±%.0fm, %.0f°)",
                  scan_topic, odom_topic, map_frame, voxel, alpha,
                  lost_reloc_enable, global_reloc_enable, max(1, reloc_confirm),
                  recover_after_s, recover_range_m, max(1, recover_max_step),
                  odom_sanity_enable, odom_sanity_abs_z, odom_sanity_rp_deg)
    rospy.spin()


if __name__ == "__main__":
    main()
