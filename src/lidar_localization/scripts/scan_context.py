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

    def _rank(self, points, topk=20):
        """对一帧扫描做描述子检索，返回按距离升序的 [(dist, idx, shift)]。"""
        Iq = compute_descriptor(points)
        rk = ring_key(Iq)
        _, idxs = self.tree.query(rk, k=min(max(1, topk), len(self.poses)))
        idxs = np.atleast_1d(idxs)
        ranked = []
        for i in idxs:
            d, shift = distance(Iq, self.descriptors[i])
            ranked.append((float(d), int(i), int(shift)))
        ranked.sort()
        return ranked

    def _place_pose(self, idx, shift):
        """由候选帧 idx + 列移位 shift 还原 T_map_body（位置取候选帧，航向做移位修正）。"""
        dyaw = yaw_offset_from_shift(shift)
        yaw = self.yaws[idx] + dyaw
        T = self.poses[idx].copy()
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                      [np.sin(yaw), np.cos(yaw), 0.0],
                      [0.0, 0.0, 1.0]])
        T[:3, :3] = R
        return T

    def query_candidates(self, points, topk=20, min_dist=0.60,
                         merge_dist=5.0, max_places=3):
        """检索一帧扫描，返回**不同地点**的锚点候选 [(T_map_body, dist), ...]。

        为什么要有这个方法（实测得出，别退回旧实现）：
          旧 `query()` 直接把 topk 里的原始距离排序，再用
          `best > 0.85*second + 0.05` 判"歧义"。但**同一地点的相邻建图帧**
          距离几乎相同（本例 0.5128 vs 0.5168，比值 1.008），这条门控会把
          最可信的命中判成歧义、直接丢弃 —— 实测本车停在图内 map(-3.6,-0.3)，
          SC 最佳与次佳都在该处，却因此被判未命中，定位长期 LOST。

          真正的歧义应看**不同地点**：先按平面位置聚类（merge_dist 内算同一
          地点），再比较"最优地点"与"次优地点"。同时把相对距离阈值放宽到
          min_dist（默认 0.60），安全性交给下游精配 inlier 门控
          （out_of_map_inlier 0.55；实测图内 0.981 / 图外 0.271，区分干净）。
        """
        if len(self.poses) == 0:
            return []
        ranked = self._rank(points, topk=topk)
        if not ranked:
            return []
        best_d = ranked[0][0]
        if best_d > min_dist:
            return []
        # 按地点聚类（取每个地点的最优帧）
        places = []
        for d, i, s in ranked:
            p = self.poses[i][:3, 3]
            hit = None
            for pl in places:
                if np.linalg.norm(p[:2] - pl["pos"][:2]) < merge_dist:
                    hit = pl
                    break
            if hit is None:
                places.append({"pos": p, "d": d, "i": i, "shift": s})
        if not places:
            return []
        # 歧义门控：最优地点 vs 次优**不同地点**
        if len(places) > 1 and places[0]["d"] > 0.85 * places[1]["d"] + 0.05:
            return []
        out = []
        for pl in places[:max_places]:
            if pl["d"] > min_dist:
                continue
            out.append((self._place_pose(pl["i"], pl["shift"]), pl["d"]))
        return out

    def query(self, points, topk=10, min_dist=0.45):
        """检索一帧扫描的全局位姿（单锚点，兼容旧调用）。

        返回 (T_map_body 4×4, distance) 或 (None, distance)。
        歧义门控改为按**不同地点**比较（见 query_candidates）。
        """
        if len(self.poses) == 0:
            return None, None
        ranked = self._rank(points, topk=topk)
        if not ranked:
            return None, None
        best_d = ranked[0][0]
        cands = self.query_candidates(points, topk=topk, min_dist=min_dist,
                                     max_places=1)
        if not cands:
            return None, best_d
        return cands[0][0], cands[0][1]


def yaw_from_R(R):
    return np.arctan2(R[1, 0], R[0, 0])
