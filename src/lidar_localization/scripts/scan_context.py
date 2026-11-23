#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scan Context 全局描述子（Kim & Kim, IROS 2018）。

把一帧"传感器系"点云压成 Nr 环 × Ns 扇区的矩阵（每格记最高点 z），
配合"环键"做旋转不变快速检索，再用列移位距离精确对齐并给出相对航向。
用于大误差/丢失后的全局重定位（先粗定位"我在哪一段"，再交给 ICP 精配）。

参考：G. Kim, A. Kim, "Scan Context: Egocentric Spatial Descriptor for
Place Recognition within 3D Point Cloud Map", IROS 2018.
"""
import numpy as np


def compute_descriptor(points, Nr=20, Ns=60, max_range=80.0):
    """points: Nx3 传感器系点云（x前 y左 z上）。返回 Nr×Ns 描述子矩阵。"""
    r = np.linalg.norm(points[:, :2], axis=1)
    m = r < max_range
    if m.sum() < 30:
        return np.zeros((Nr, Ns))
    p = points[m]
    r = r[m]
    ring = np.clip((r / max_range * Nr).astype(np.int64), 0, Nr - 1)
    az = np.arctan2(p[:, 1], p[:, 0])                      # -pi .. pi
    sector = (np.floor((az + np.pi) / (2.0 * np.pi) * Ns).astype(np.int64)) % Ns
    desc = np.zeros((Nr, Ns))
    np.maximum.at(desc, (ring, sector), p[:, 2])
    return desc


def ring_key(desc):
    """环键：每行的均值，旋转不变（对扇区求平均）。返回 Nr 维向量。"""
    return desc.mean(axis=1)


def distance(Iq, Ic):
    """列移位下的余弦距离。返回 (最小距离, 使 Ic 对齐到 Iq 的移位扇区数)。"""
    Ns = Iq.shape[1]
    nq = float(np.linalg.norm(Iq))
    nc = float(np.linalg.norm(Ic))
    if nq < 1e-9 or nc < 1e-9:
        return 1.0, 0
    best = 1.0
    best_shift = 0
    for s in range(Ns):
        Ic_s = np.roll(Ic, s, axis=1)
        d = 1.0 - float((Iq * Ic_s).sum()) / (nq * nc)
        if d < best:
            best, best_shift = d, s
    return best, best_shift


def yaw_offset_from_shift(shift, Ns=60):
    """把"列移位扇区数"转成相对航向角（弧度）。

    约定：query = candidate 绕 z 轴旋转了 Δyaw（右手正方向）时，
    需要把 candidate 描述子滚 shift 个扇区才能对齐 query，
    则 Δyaw = +shift * 2π/Ns（经验证）。返回 Δyaw（弧度）。
    """
    return shift * (2.0 * np.pi / Ns)


class ScanContextDB(object):
    """离线建好的描述子库，供在线检索。"""

    def __init__(self, descriptors, ring_keys, poses, yaws):
        """descriptors: K×Nr×Ns；ring_keys: K×Nr；poses: K×4×4（map 系机体系位姿）；
        yaws: K（每帧机体系的航向角，弧度）。"""
        self.descriptors = descriptors
        self.ring_keys = ring_keys
        self.poses = poses
        self.yaws = yaws
        from scipy.spatial import cKDTree
        self.tree = cKDTree(ring_keys)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["descriptors"], z["ring_keys"], z["poses"], z["yaws"])

    def query(self, points, topk=10, min_dist=0.45):
        """检索一帧扫描（传感器系）的全局位姿。

        返回 (T_map_body 4×4, distance) 或 (None, None)。
        T_map_body 是"机体系在 map 中的位姿"（含相对航向修正）。

        除了绝对距离阈值，还做"最优/次优比"门控：自相似场景里最优和次优
        很接近时（例如 0.50 vs 0.52），说明匹配歧义，宁可判未命中也不要乱跳。
        """
        if len(self.poses) == 0:
            return None, None
        Iq = compute_descriptor(points)
        rk = ring_key(Iq)
        _, idxs = self.tree.query(rk, k=min(topk, len(self.poses)))
        idxs = np.atleast_1d(idxs)
        best_i, best_d, best_shift = -1, 1e9, 0
        dists = []
        for i in idxs:
            d, shift = distance(Iq, self.descriptors[i])
            dists.append(d)
            if d < best_d:
                best_i, best_d, best_shift = int(i), d, shift
        if best_d > min_dist:
            return None, best_d
        dists.sort()
        if len(dists) > 1 and best_d > 0.85 * dists[1] + 0.05:
            return None, best_d
        # 相对航向修正：query_yaw = candidate_yaw + Δyaw
        dyaw = yaw_offset_from_shift(best_shift)
        yaw = self.yaws[best_i] + dyaw
        T = self.poses[best_i].copy()
        # 用修正后的航向替换候选帧的航向（位置保持候选帧位置，即"我在哪一段"）
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                      [np.sin(yaw), np.cos(yaw), 0.0],
                      [0.0, 0.0, 1.0]])
        T[:3, :3] = R
        return T, best_d


def yaw_from_R(R):
    return np.arctan2(R[1, 0], R[0, 0])
