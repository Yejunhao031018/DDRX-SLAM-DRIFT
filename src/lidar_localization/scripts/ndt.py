#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""numpy 版 NDT（Normal Distributions Transform）扫描匹配。

把"地图"按体素建成高斯分布（均值 + 协方差），把"扫描"变换后逐点查体素算似然，
用 Gauss-Newton 最大化似然得到位姿。相比点 ICP：
  * 不依赖点与点的对应（抗自相似/密度变化）
  * 无逐点最近邻搜索（快一个量级）

参考：
  - Biber & Strasser, "The Normal Distributions Transform: A New Approach to
    Laser Scan Matching", IROS 2003.
  - Magnusson, "The Three-Dimensional Normal-Distributions Transform", PhD thesis, 2009.
  - PCL pcl::NormalDistributionsTransform；koide3/ndt_omp（hdl_localization 的 NDT 实现）。
"""
import math

import numpy as np


def rodrigues(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + math.sin(a) / a * K + (1 - math.cos(a)) / (a * a) * (K @ K)


class NDTMap(object):
    """体素化高斯地图 + Gauss-Newton 扫描匹配。"""

    def __init__(self, points, resolution=0.5, min_points=5, min_eig=1e-3):
        self.resolution = resolution
        self.mu_arr = None        # (V,3) 体素均值
        self.inv_arr = None       # (V,3,3) 体素协方差之逆
        self.key_map = None       # (i,j,k) -> 体素 id
        self._build(points, min_points, min_eig)

    def _build(self, points, min_points, min_eig):
        res = self.resolution
        idx = np.floor(points / res).astype(np.int64)
        keys, inverse = np.unique(idx, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        sinv = inverse[order]
        pts = points[order]
        starts = np.concatenate([[0], np.where(np.diff(sinv) != 0)[0] + 1, [len(points)]])
        n = starts[1:] - starts[:-1]

        # 每体素的均值 + 协方差（向量化：reduceat 累加一次/二次矩）
        sums = np.add.reduceat(pts, starts[:-1], axis=0)
        xx = pts[:, :, None] * pts[:, None, :]
        xx_sum = np.add.reduceat(xx, starts[:-1], axis=0)
        mu = sums / n[:, None]
        cov = (xx_sum - n[:, None, None] * mu[:, :, None] * mu[:, None, :]) / \
              np.maximum(n[:, None, None] - 1, 1)
        # 特征值正则化：把小特征值抬到 min_eig，避免平面/线状退化
        w, V = np.linalg.eigh(cov)
        w = np.maximum(w, min_eig)
        cov_reg = np.einsum("vij,vj,vkj->vik", V, w, V)
        inv = np.linalg.inv(cov_reg)

        keep = n >= min_points
        self.mu_arr = mu[keep]
        self.inv_arr = inv[keep]
        self.key_map = {tuple(k): i for i, k in enumerate(keys[keep])}

    def align(self, src, T0, iters=30, max_rot=0.5, max_t=1.0,
              maha_thresh=3.0, tol=1e-4, dof=None):
        """把 src（Nx3）对齐到本地图，T0 为初值。返回 (T, 内点率, 平均似然)。
        dof 指定活跃自由度（默认 6 个全自由）；3 自由度给 (2,3,4) = (rz,tx,ty)。"""
        active = list(range(6)) if dof is None else list(dof)
        R = T0[:3, :3].copy()
        t = T0[:3, 3].copy()
        res = self.resolution
        inlier_ratio = 0.0
        avg_score = 0.0
        for _ in range(iters):
            p = (R @ src.T).T + t
            idx = np.floor(p / res).astype(np.int64)
            ids = np.array([self.key_map.get((a, b, c), -1)
                            for a, b, c in zip(idx[:, 0], idx[:, 1], idx[:, 2])])
            valid = ids >= 0
            if valid.sum() < 10:
                break
            ids = ids[valid]
            mu = self.mu_arr[ids]
            inv = self.inv_arr[ids]
            q = p[valid] - mu
            invq = np.einsum("mij,mj->mi", inv, q)
            maha2 = np.einsum("mi,mi->m", q, invq)
            ok = maha2 < maha_thresh * maha_thresh
            if ok.sum() < 10:
                break
            mu = mu[ok]; inv = inv[ok]; q = q[ok]; invq = invq[ok]
            maha2 = maha2[ok]; pv = p[valid][ok]
            f = np.exp(-0.5 * maha2)
            g_q = -f[:, None] * invq
            H_q = f[:, None, None] * (invq[:, :, None] * invq[:, None, :] - inv)
            # J = [-[p']x, I]  (3x6)
            J = np.zeros((len(pv), 3, 6))
            J[:, 0, 1] = pv[:, 2]; J[:, 0, 2] = -pv[:, 1]
            J[:, 1, 0] = -pv[:, 2]; J[:, 1, 2] = pv[:, 0]
            J[:, 2, 0] = pv[:, 1]; J[:, 2, 1] = -pv[:, 0]
            J[:, :, 3:] = np.eye(3)
            g_total = np.einsum("mji,mj->i", J, g_q)
            H_total = np.einsum("mji,mjk,mkl->il", J, H_q, J)
            try:
                dxa = np.linalg.solve(H_total[np.ix_(active, active)], -g_total[active])
            except np.linalg.LinAlgError:
                break
            dx = np.zeros(6)
            dx[active] = dxa
            dx[:3] = np.clip(dx[:3], -max_rot, max_rot)
            dx[3:] = np.clip(dx[3:], -max_t, max_t)
            dR = rodrigues(dx[:3])
            R = dR @ R
            t = dR @ t + dx[3:]   # 左乘更新：平移也要跟着旋转（与 Jacobian -[p']× 对应）
            inlier_ratio = float(ok.sum()) / max(len(src), 1)
            avg_score = float(f.mean())
            if np.linalg.norm(dx) < tol:
                break
        T = np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]])
        return T, inlier_ratio, avg_score
