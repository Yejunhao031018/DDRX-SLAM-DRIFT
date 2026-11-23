#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线回环检测 + 位姿图优化（PGO），用于修正 FAST-LIVO2 纯 LIO 的累积漂移。

为什么需要它：纯 LIO 是纯递推估计，没有任何全局约束，1 km 跑下来会有几米的累积误差
（实测 6.75%）。回环把"回到同一个地方"变成一条约束，再对所有关键帧做一次全局优化，
误差就会被摊平到整条轨迹上。

整条流水线（全部离线，只依赖 numpy/scipy）：

  1) 关键帧 + 位姿          来自 map/<名字>/ 下按 interval 存的关键帧 pcd + lidar_poses.txt
  2) Scan Context 描述子    把每帧投影成 20x60 的极坐标栅格（每格取最大 z），
                            用"环键"(每环平均值)做旋转不变粗筛
  3) 候选 + ICP 校验        粗筛出的候选对用 ICP 精配准，得到真实相对位姿，
                            并检查内点率/RMSE，不合格的丢弃（防误回环）
  4) 位姿图优化             节点=关键帧，边=相邻里程计约束 + 回环约束，
                            Levenberg-Marquardt + Huber 鲁棒核求解
  5) 输出                   优化后的位姿 optimized_poses.txt
                            按新位姿重投影得到的修正地图 map_optimized.ply

用法：

  # ① 正式用法：跑图时开关键帧保存
  #   mid360_lio*.yaml 里设  pcd_save: { interval: 15 }   （每 15 帧 ≈ 1.5 s 存一个关键帧）
  python3 scripts/loop_closure.py --dir map/outdoor_loop

  # ② 没有关键帧也能跑：从已经合并好的地图里按轨迹切出伪关键帧
  python3 scripts/loop_closure.py --from-merged map/map_1116_yjh/map.ply \
          --poses map/map_1116_yjh/lidar_poses.txt

  # ③ 自检（合成闭环数据，验证优化器数学正确性）
  python3 scripts/loop_closure.py --selftest
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_map import read_ply, write_ply, voxel_dedupe  # noqa: E402


def load_poses(path):
    """读 lidar_poses.txt：每行 t x y z qx qy qz qw -> (N,8)"""
    if not path or not os.path.exists(path):
        return None
    P = np.loadtxt(path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    return P


# ============================================================================
# SE(3) 基础运算（xi = [rho(平移); phi(旋转)]，与 SE3::exp/log 一致）
# ============================================================================
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)


def so3_exp(phi):
    th = np.linalg.norm(phi)
    if th < 1e-10:
        return np.eye(3) + skew(phi)
    k = phi / th
    K = skew(k)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def so3_log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - th < 1e-6:            # 接近 pi，用对称部分求轴
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0, None))
        # 取符号，保证与反对称部分一致
        for i in range(3):
            if axis[i] > 1e-8:
                v = A[:, i] / axis[i]
                v[np.abs(v) < 1e-8] = 0
                axis = v / np.linalg.norm(v)
                break
        return axis * th
    return th / (2.0 * np.sin(th)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def se3_exp(xi):
    rho, phi = xi[:3], xi[3:]
    R = so3_exp(phi)
    th = np.linalg.norm(phi)
    if th < 1e-10:
        V = np.eye(3) + 0.5 * skew(phi)
    else:
        K = skew(phi) / th
        V = (np.eye(3) + (1 - np.cos(th)) / th * K
             + (th - np.sin(th)) / th * (K @ K))
    return R, V @ rho


def se3_log(R, t):
    phi = so3_log(R)
    th = np.linalg.norm(phi)
    if th < 1e-10:
        Vinv = np.eye(3) - 0.5 * skew(phi)
    else:
        K = skew(phi) / th
        Vinv = (np.eye(3) - 0.5 * th * K
                + (1 - th * (1 + np.cos(th)) / (2 * np.sin(th))) * (K @ K))
    return np.concatenate([Vinv @ t, phi])


def se3_inv(R, t):
    Rt = R.T
    return Rt, -Rt @ t


def se3_mul(R1, t1, R2, t2):
    return R1 @ R2, R1 @ t2 + t1


def pose_matrix(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ============================================================================
# Scan Context 描述子
# ============================================================================
def scan_context(pts, n_rings=20, n_sectors=60, max_r=40.0):
    """把点云(机体系)投到极坐标栅格，每格取"占用强度"并归一到 0~1。

    原始 Scan Context 用格内最大高度，但绝对高度在不同场景差很多，距离阈值不好定；
    这里用归一化占用率（格内点数 / 最密格点数），距离尺度与场景无关，阈值稳定。
    同时把"最密格"的真实高度记下来，作为场景尺度参考（打印用）。
    """
    r = np.hypot(pts[:, 0], pts[:, 1])
    m = (r > 0.5) & (r < max_r)
    sc = np.zeros((n_rings, n_sectors), dtype=np.float32)
    if not np.any(m):
        return sc
    pts, r = pts[m], r[m]
    ring = np.clip((r / max_r * n_rings).astype(int), 0, n_rings - 1)
    th = np.arctan2(pts[:, 1], pts[:, 0])
    sector = np.clip(((th + np.pi) / (2 * np.pi) * n_sectors).astype(int), 0, n_sectors - 1)
    cnt = np.zeros((n_rings, n_sectors), dtype=np.float32)
    np.add.at(cnt, (ring, sector), 1.0)
    zmax = np.zeros((n_rings, n_sectors), dtype=np.float32)
    np.maximum.at(zmax, (ring, sector), pts[:, 2].astype(np.float32))
    mx = max(float(cnt.max()), 1.0)
    sc = cnt / mx
    # 用高度做一次加权，保留竖直结构的可区分性（-5~25 m 映射到 0~1）
    h = np.clip((zmax + 5.0) / 30.0, 0.0, 1.0)
    return 0.5 * sc + 0.5 * h * (sc > 0)


def sc_distance_matrix(scs):
    """全对 Scan Context 距离矩阵（对每个 pair 取最优列循环移位 = 最优相对偏航）。

    用 FFT 沿 sector 轴做循环相关，N=300 量级只需 ~1 s；比"环键粗筛"可靠得多
    （环键对自相似场景排序很差，会把真回环排到候选之外）。
    """
    N, R, S = scs.shape
    A = scs.reshape(N, -1).astype(np.float64)
    sq = (A ** 2).sum(axis=1)
    F = np.fft.rfft(scs, axis=2)                    # (N, R, S//2+1)
    D = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        corr = np.fft.irfft(F[i][None, :, :] * np.conj(F), n=S, axis=2)   # (N, R, S)
        best = corr.max(axis=(1, 2))
        D[i] = sq[i] + sq - 2 * best
    np.fill_diagonal(D, np.inf)
    return D / (R * S)


def ring_key(sc):
    return sc.mean(axis=1)


def sc_distance(a, b):
    """两份 Scan Context 的距离（对所有列循环移位取最小，等价于搜索相对偏航）。"""
    n_s = a.shape[1]
    best, best_shift = 1e18, 0
    for s in range(n_s):
        d = np.sum((a - np.roll(b, s, axis=1)) ** 2)
        if d < best:
            best, best_shift = d, s
    return best / a.size, best_shift


# ============================================================================
# ICP（点到点 + kd-tree，够用且稳）
# ============================================================================
def icp(src, dst, T0, max_iter=60, max_corr=0.5, tol=1e-5,
        coarse=(2.0, 1.0, 0.5)):
    """点到点 ICP。coarse 给出由粗到细的关联距离序列，便于从较大初始误差收敛。"""
    if len(src) < 50 or len(dst) < 50:
        return T0.copy(), 1e9, 0.0
    tree = cKDTree(dst)
    T = T0.copy()
    corr_seq = list(coarse) + [max_corr]
    for ci, cc in enumerate(corr_seq):
        iters = max_iter if ci == len(corr_seq) - 1 else max(10, max_iter // 3)
        prev = None
        for _ in range(iters):
            P = src @ T[:3, :3].T + T[:3, 3]
            if not np.all(np.isfinite(P)):
                return T0.copy(), 1e9, 0.0
            d, idx = tree.query(P, k=1, workers=-1)
            mask = d < cc
            if mask.sum() < 20:
                break
            A, B = P[mask], dst[idx[mask]]
            ca, cb = A.mean(axis=0), B.mean(axis=0)
            H = (A - ca).T @ (B - cb)
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1] *= -1
                R = Vt.T @ U.T
            t = cb - R @ ca
            T[:3, :3] = R @ T[:3, :3]
            T[:3, 3] = R @ T[:3, 3] + t
            err = float(np.sqrt(np.mean(d[mask] ** 2)))
            if prev is not None and abs(prev - err) < tol:
                break
            prev = err
    P = src @ T[:3, :3].T + T[:3, 3]
    d, _ = tree.query(P, k=1, workers=-1)
    mask = d < max_corr
    rmse = float(np.sqrt(np.mean(d[mask] ** 2))) if mask.any() else 1e9
    return T, rmse, float(mask.mean())


# ============================================================================
# 位姿图优化（LM + Huber，数值雅可比，稀疏法方程）
# ============================================================================
# 旋转残差（弧度）与位移残差（米）量纲不同：一个 2° 误差只有 0.035，"看似很小"，
# 而 1 m 位移误差是 1.0。若直接相加，优化器会只顾位移、放着姿态错不管。
# 这里把旋转残差乘上一个特征长度（等价于各向同性但量纲统一的权重），
# 3 m 大约对应"姿态误差 1° 相当于 5 cm 位置偏差"的量级关系。
ROT_SCALE = 3.0


def edge_residual(Ri, ti, Rj, tj, Rz, tz):
    """e = Log( Z^-1 * Ti^-1 * Tj )，返回 [rho; phi*ROT_SCALE]。"""
    Rij, tij = se3_mul(*se3_inv(Ri, ti), Rj, tj)
    Rz_i, tz_i = se3_inv(Rz, tz)
    Re, te = se3_mul(Rz_i, tz_i, Rij, tij)
    xi = se3_log(Re, te)
    out = xi.copy()
    out[3:] *= ROT_SCALE
    return out


def pose_graph_cost(poses, edges):
    """鲁棒（Huber）加权后的总代价。"""
    cost = 0.0
    for (i, j, Rz, tz, w, c) in edges:
        e = edge_residual(poses[i][0], poses[i][1], poses[j][0], poses[j][1], Rz, tz)
        ne = np.linalg.norm(e)
        w_eff = w * (1.0 if ne <= c else c / max(ne, 1e-9))
        cost += w_eff * ne * ne
    return cost


def build_normal_equations(Rs, ts, edges, nvar):
    """返回 (H, g)：H = Σ JᵀJ，g = Σ Jᵀe（左扰动，数值中心差分）。"""
    rows, cols, vals = [], [], []
    g = np.zeros(nvar)
    h = 1e-6
    for (i, j, Rz, tz, w, c) in edges:
        e = edge_residual(Rs[i], ts[i], Rs[j], ts[j], Rz, tz)
        ne = np.linalg.norm(e)
        w_eff = w * (1.0 if ne <= c else c / max(ne, 1e-9))     # Huber 权
        Ji = np.zeros((6, 6))
        Jj = np.zeros((6, 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            Rp, tp = se3_exp(d)
            Rn, tn = se3_exp(-d)
            Ji[:, k] = (edge_residual(Rp @ Rs[i], Rp @ ts[i] + tp, Rs[j], ts[j], Rz, tz)
                        - edge_residual(Rn @ Rs[i], Rn @ ts[i] + tn, Rs[j], ts[j], Rz, tz)) / (2 * h)
            Jj[:, k] = (edge_residual(Rs[i], ts[i], Rp @ Rs[j], Rp @ ts[j] + tp, Rz, tz)
                        - edge_residual(Rs[i], ts[i], Rn @ Rs[j], Rn @ ts[j] + tn, Rz, tz)) / (2 * h)
        for (node, J) in ((i, Ji), (j, Jj)):
            if node == 0:
                continue
            base = 6 * (node - 1)
            g[base:base + 6] += w_eff * (J.T @ e)          # 梯度（非负号！）
            JtJ = w_eff * (J.T @ J)
            for r in range(6):
                rows.extend([base + r] * 6)
                cols.extend(range(base, base + 6))
                vals.extend(JtJ[r, :].tolist())
    H = sp.coo_matrix((vals, (rows, cols)), shape=(nvar, nvar)).tocsr()
    return H, g


def optimize_pose_graph(poses, edges, iters=60, verbose=True):
    """poses: list of (R,t)；edges: list of (i, j, Rz, tz, 权重, 鲁棒核尺度)。
    Levenberg-Marquardt + Huber，节点 0 固定。"""
    n = len(poses)
    Rs = [p[0].copy() for p in poses]
    ts = [p[1].copy() for p in poses]
    nvar = 6 * (n - 1)

    cost = pose_graph_cost(list(zip(Rs, ts)), edges)
    if verbose:
        print("  [PGO] 初始 cost=%.6g" % cost)
    lam = 1e-4
    for it in range(iters):
        H, g = build_normal_equations(Rs, ts, edges, nvar)
        scale = float(H.diagonal().mean()) if H.nnz else 1.0
        accepted = False
        for _ in range(10):                              # 内层：调阻尼直到代价下降
            A = H + lam * sp.identity(nvar, format="csr") * max(scale, 1e-12)
            try:
                dx = spla.spsolve(A.tocsc(), -g)         # 下降方向：dx = -H⁻¹g
            except Exception:
                lam *= 10.0
                continue
            if not np.all(np.isfinite(dx)):
                lam *= 10.0
                continue
            newRs, newts = list(Rs), list(ts)
            for node in range(1, n):
                d = dx[6 * (node - 1):6 * node]
                Rp, tp = se3_exp(d)
                newRs[node] = Rp @ Rs[node]
                newts[node] = Rp @ ts[node] + tp
            newcost = pose_graph_cost(list(zip(newRs, newts)), edges)
            if newcost < cost:
                Rs, ts, cost = newRs, newts, newcost
                lam = max(lam * 0.4, 1e-9)
                accepted = True
                break
            lam *= 8.0
        if verbose and (it % 5 == 0 or not accepted):
            print("  [PGO] iter %2d  cost=%.6g  lambda=%.1e%s" % (
                it, cost, lam, "" if accepted else "  (无法进一步下降)"))
        if not accepted:
            break
        if np.linalg.norm(dx) < 1e-8:
            if verbose:
                print("  [PGO] 增量足够小，收敛于第 %d 次迭代" % it)
            break
    if verbose:
        print("  [PGO] 最终 cost=%.6g" % cost)
    return list(zip(Rs, ts)), cost


# ============================================================================
# 数据加载
# ============================================================================
def load_keyframe_dir(run_dir, stride=1, max_pts=4000, max_kf=0):
    """从一次运行目录读关键帧 pcd + 对应位姿。"""
    poses = load_poses(os.path.join(run_dir, "lidar_poses.txt"))
    if poses is None:
        raise RuntimeError("找不到 %s/lidar_poses.txt" % run_dir)
    files = sorted(glob.glob(os.path.join(run_dir, "*.pcd")))
    kf = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            tname = float(stem)
        except ValueError:
            continue    # all_raw_points.pcd 之类
        kf.append((tname, f))
    if not kf:
        raise RuntimeError(
            "目录 %s 里没有关键帧 pcd —— 这一轮是按 pcd_save/interval = -1 跑的，"
            "只保存了合并后的地图，没有逐关键帧点云，无法做回环。\n"
            "  解决办法（需要再走一次同一条路线，换个新名字）：\n"
            "    KF_INTERVAL=15 bash scripts/run_mid360.sh %s\n"
            "    python3 scripts/loop_closure.py --dir map/%s"
            % (run_dir, os.path.basename(os.path.normpath(run_dir)) + "_kf",
               os.path.basename(os.path.normpath(run_dir)) + "_kf"))
    if stride > 1:
        kf = kf[::stride]
    if max_kf and len(kf) > max_kf:
        sel = np.linspace(0, len(kf) - 1, max_kf).astype(int)
        kf = [kf[i] for i in sel]
    from pcd_preview import read_pcd
    from scipy.spatial import cKDTree as _KD
    tree = _KD(poses[:, 0:1])   # 第 0 列是时间戳
    out = []
    for (tname, f) in kf:
        _, idx = tree.query([[tname]], k=1)
        idx = int(idx[0])
        R, t = quat_to_rot(poses[idx, 4:8]), poses[idx, 1:4]
        pts = read_pcd(f)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 0:
            continue
        pts_b = (pts - t) @ R          # 世界系 -> 机体系
        if len(pts_b) > max_pts:
            sel = np.random.default_rng(0).choice(len(pts_b), max_pts, replace=False)
            pts_b = pts_b[sel]
        out.append({"time": tname, "body": pts_b, "R": R, "t": t})
    return out


def load_from_merged(map_path, poses_path, radius=20.0, stride=15, max_pts=4000, max_kf=0,
                     src_voxel=0.3, split_mode_="nearest", global_dummy=None):
    """没有关键帧时：从已合并的地图里，按轨迹每隔一段切一块"伪关键帧"。

    注意这是个退路方案：同一批点会出现在多个伪关键帧里（真实的逐帧关键帧没有这个问题），
    只适合"手头只有合并后的地图、想先把漂移掰回来看看"的场景。
    """
    poses = load_poses(poses_path)
    if poses is None:
        raise RuntimeError("找不到位姿文件: %s" % poses_path)
    print("读取地图 %s ..." % map_path)
    pts = read_ply(map_path)[0]
    pts = pts[np.isfinite(pts).all(axis=1)]
    print("  地图点数 %s" % format(len(pts), ","))
    if src_voxel > 0:
        pts = voxel_dedupe(pts, src_voxel)
        print("  降采样到 %.2f m 体素: %s 点（加速检索与切块）" % (
            src_voxel, format(len(pts), ",")))
    tree = cKDTree(pts[:, :2])
    idxs = list(range(0, len(poses), stride))
    if max_kf and len(idxs) > max_kf:
        picks = np.linspace(0, len(idxs) - 1, max_kf).astype(int)
        idxs = [idxs[i] for i in picks]          # ★ 注意：先在 idxs 里选，再映射回位姿下标
    # nearest 模式：先把每个点分配给"最近的关键帧"，切块时不重复取点
    nearest = None
    if split_mode_ == "nearest":
        sub_tree = cKDTree(poses[idxs][:, 1:3])
        _, nearest = sub_tree.query(pts[:, :2], k=1, workers=-1)
    out = []
    for k, i in enumerate(idxs):
        t = poses[i, 1:4]
        R = quat_to_rot(poses[i, 4:8])
        sel = tree.query_ball_point(t[:2], radius)
        if split_mode_ == "nearest":
            sel = [si for si in sel if nearest[si] == k]
        if len(sel) < 100:
            continue
        p = pts[sel]
        keep = np.abs(p[:, 2] - t[2]) < 40.0
        p = p[keep]
        if len(p) < 100:
            continue
        p_b = (p - t) @ R
        if len(p_b) > max_pts:
            sel2 = np.random.default_rng(k).choice(len(p_b), max_pts, replace=False)
            p_b = p_b[sel2]
        out.append({"time": poses[i, 0], "body": p_b, "R": R, "t": t})
    print("  切出伪关键帧 %d 个（每 %d 帧取一个，半径 %.0f m）" % (len(out), stride, radius))
    return out


def quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ============================================================================
# 主流程
# ============================================================================
def detect_loops(kfs, args, gt_pos=None):
    print("\n[2] 计算 Scan Context 描述子 ...")
    t0 = time.time()
    for kf in kfs:
        kf["sc"] = scan_context(kf["body"], max_r=args.max_range)
        kf["rk"] = ring_key(kf["sc"])
    print("  %d 个关键帧, 用时 %.1fs" % (len(kfs), time.time() - t0))

    ts = np.array([kf["t"] for kf in kfs])
    scs = np.array([kf["sc"] for kf in kfs])
    print("  计算全对 Scan Context 距离矩阵 ...")
    Dsc = sc_distance_matrix(scs)

    print("\n[3] 检索候选 + ICP 校验 ...")
    loops = []
    tried = 0
    for i in range(len(kfs)):
        cand = []
        order = np.argsort(Dsc[i])
        n_take = 0
        for j in order:
            j = int(j)
            if j >= i - args.min_gap:
                continue
            if args.search_radius > 0 and np.linalg.norm(ts[i] - ts[j]) > args.search_radius:
                continue
            d = float(Dsc[i, j])
            if d > args.sc_thresh:
                break
            _, shift = sc_distance(kfs[i]["sc"], kfs[j]["sc"])
            cand.append((d, shift, j))
            n_take += 1
            if n_take >= args.max_cand:
                break
        cand.sort()
        for (d, shift, j) in cand[:args.max_cand]:
            tried += 1
            # 初始猜测：里程计相对位姿 + Scan Context 给的偏航
            Rz0, tz0 = se3_mul(*se3_inv(kfs[j]["R"], kfs[j]["t"]), kfs[i]["R"], kfs[i]["t"])
            yaw = 2 * np.pi * shift / kfs[i]["sc"].shape[1]
            Ryaw, _ = se3_exp(np.array([0, 0, 0, 0, 0, yaw]))
            Rz0, tz0 = se3_mul(Rz0, tz0, Ryaw, np.zeros(3))
            # 双初值：(a) 里程计相对位姿；(b) "同一地点"先验（平移置零 + SC 给的偏航）
            inits = [pose_matrix(Rz0, tz0), pose_matrix(Ryaw, np.zeros(3))]
            best = None
            for T0 in inits:
                T, rmse, inl = icp(kfs[i]["body"], kfs[j]["body"], T0,
                                   max_corr=args.icp_max_corr)
                if best is None or (inl, -rmse) > (best[2], -best[1]):
                    best = (T, rmse, inl)
            T, rmse, inlier = best
            ok = (inlier >= args.icp_min_inlier) and (rmse <= args.icp_max_rmse)
            # 序列一致性：真回环在"下一帧"上也能对齐，且相对位姿应该差不多（抑制自相似造成的假回环）
            if ok and args.seq_check and (i + 1 < len(kfs)) and (j + 1 < i):
                T2, rmse2, inl2 = icp(kfs[i + 1]["body"], kfs[j + 1]["body"], T,
                                      max_corr=args.icp_max_corr)
                dt = np.linalg.norm(T2[:3, 3] - T[:3, 3])
                dR = np.linalg.norm(so3_log(T2[:3, :3].T @ T[:3, :3]))
                if not ((inl2 >= args.icp_min_inlier * 0.8) and dt < args.seq_tol_t
                        and dR < args.seq_tol_r):
                    ok = False
                    print("      序列一致性不通过: 下一帧 rmse=%.3f 内点=%.2f dt=%.2f dR=%.1f°" % (
                        rmse2, inl2, dt, np.degrees(dR)))
            extra = ""
            if gt_pos is not None:
                dd = float(np.linalg.norm(gt_pos[i] - gt_pos[j]))
                extra = "  真值间距=%.1f m[%s]" % (
                    dd, "真回环" if dd < args.truth_radius else "假")
            print("    kf %3d <-> %3d  SC=%.3f  ICP rmse=%.3f m  内点=%.2f%s  %s" % (
                i, j, d, rmse, inlier, extra, "✓ 回环" if ok else "✗ 丢弃"))
            if ok:
                loops.append((j, i, T[:3, :3], T[:3, 3]))
    print("  尝试 %d 对，接受回环 %d 条" % (tried, len(loops)))
    return loops


def build_and_optimize(kfs, loops, args):
    poses = [(kf["R"], kf["t"]) for kf in kfs]
    edges = []
    # 相邻关键帧：里程计约束（权重高，鲁棒核宽）
    for i in range(len(kfs) - 1):
        Rz, tz = se3_mul(*se3_inv(poses[i][0], poses[i][1]), poses[i + 1][0], poses[i + 1][1])
        edges.append((i, i + 1, Rz, tz, args.odom_weight, 10.0))
    # 回环约束（权重按 ICP 质量略降，鲁棒核 1 m）
    for (i, j, Rz, tz) in loops:
        edges.append((i, j, Rz, tz, args.loop_weight, 1.0))
    print("\n[4] 位姿图优化：%d 个节点, %d 条边（回环 %d）" % (len(poses), len(edges), len(loops)))
    t0 = time.time()
    new_poses, cost = optimize_pose_graph(poses, edges, iters=args.pgo_iters)
    print("  优化用时 %.1fs" % (time.time() - t0))
    return poses, new_poses


def _write_poses_only(kfs, new, args):
    """只写优化位姿，不重建点云（回环不可信时用）。"""
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "optimized_poses.txt")
    with open(path, "w") as f:
        for kf, (R, t) in zip(kfs, new):
            q = rot_to_quat(R)
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % (
                kf["time"], t[0], t[1], t[2], q[0], q[1], q[2], q[3]))
    print("已保存优化位姿: %s（未重建点云）" % path)


def write_outputs(kfs, old, new, args):
    out_dir = args.out_dir or os.path.dirname(kfs[0].get("_path", "") or "") or "."
    os.makedirs(out_dir, exist_ok=True)          # 目录不存在时自动创建
    # 位姿
    path = os.path.join(args.out_dir, "optimized_poses.txt")
    with open(path, "w") as f:
        for kf, (R, t) in zip(kfs, new):
            q = rot_to_quat(R)
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % (
                kf["time"], t[0], t[1], t[2], q[0], q[1], q[2], q[3]))
    print("\n已保存优化位姿: %s" % path)

    # 修正后的地图
    print("[5] 按新位姿重投影点云并合并 ...")
    allpts = []
    for kf, (Ro, to), (Rn, tn) in zip(kfs, old, new):
        # 机体系点 -> 世界系（用新位姿）
        P = kf["body"] @ Rn.T + tn
        allpts.append(P)
    pts = np.vstack(allpts)
    pts = voxel_dedupe(pts, args.voxel)
    out_ply = os.path.join(args.out_dir, "map_optimized.ply")
    write_ply(out_ply, pts)
    print("  修正地图: %s (%d 点, %.1f MB)" % (out_ply, len(pts), os.path.getsize(out_ply) / 1e6))
    return out_ply


def rot_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def selftest(args):
    """合成一个闭环轨迹 + 漂移，验证优化器能把误差压下去。"""
    print("==== 自检：合成闭环位姿图 ====")
    n = 120
    gt, _ = [], None
    Rg = np.eye(3)
    for k in range(n):
        ang = 2 * np.pi * k / (n - 1)
        t = np.array([20 * np.cos(ang), 20 * np.sin(ang), 0.0])
        gt.append((so3_exp(np.array([0, 0, ang + np.pi / 2])), t))
    # 里程计 = 真值 + 逐步累积的尺度/偏航误差
    odom = [gt[0]]
    for k in range(1, n):
        Rz, tz = se3_mul(*se3_inv(gt[k - 1][0], gt[k - 1][1]), gt[k][0], gt[k][1])
        tz = tz * 1.01                                   # 1% 尺度误差
        Rz = Rz @ so3_exp(np.array([0, 0, 0.0006]))      # 每步 0.03° 偏航误差
        R, t = se3_mul(*odom[-1], Rz, tz)
        odom.append((R, t))
    err_before = np.linalg.norm(odom[-1][1] - odom[0][1])
    print("  合成 %d 个节点，里程计漂移（首末差）: %.3f m" % (n, err_before))

    edges = []
    for i in range(n - 1):
        Rz, tz = se3_mul(*se3_inv(odom[i][0], odom[i][1]), odom[i + 1][0], odom[i + 1][1])
        edges.append((i, i + 1, Rz, tz, 1.0, 10.0))
    # 一条"真实"回环：真值首末之间的相对位姿
    Rz, tz = se3_mul(*se3_inv(gt[0][0], gt[0][1]), gt[-1][0], gt[-1][1])
    edges.append((0, n - 1, Rz, tz, 1.0, 1.0))

    new, _ = optimize_pose_graph(odom, edges, iters=40)
    err_after = np.linalg.norm(new[-1][1] - new[0][1])
    # 与真值的平均位置误差
    e_odom = np.mean([np.linalg.norm(odom[k][1] - gt[k][1]) for k in range(n)])
    e_opt = np.mean([np.linalg.norm(new[k][1] - gt[k][1]) for k in range(n)])
    print("  闭环残余（首末差）: %.3f m -> %.3f m" % (err_before, err_after))
    print("  相对真值平均位置误差: %.3f m -> %.3f m" % (e_odom, e_opt))
    ok = err_after < err_before * 0.2 and e_opt < e_odom
    print("  自检结果: %s" % ("通过 ✓" if ok else "未通过 ✗"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="离线回环检测 + 位姿图优化")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--dir", help="一次运行目录（含 lidar_poses.txt 与关键帧 pcd）")
    src.add_argument("--from-merged", help="从已合并的地图切伪关键帧（无关键帧时的退路）")
    src.add_argument("--selftest", action="store_true", help="位姿图数学自检（快）")
    src.add_argument("--selftest-full", action="store_true", help="完整链路自检（合成场景+描述子+ICP+PGO）")
    ap.add_argument("--poses", help="--from-merged 时的位姿文件")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认与输入同目录）")
    ap.add_argument("--max-range", type=float, default=40.0, help="Scan Context 外径 (m)")
    ap.add_argument("--search-radius", type=float, default=0.0,
                    help="回环候选的空间门限 (m)，0=不限制（漂移大时必须不限制）")
    ap.add_argument("--min-gap", type=int, default=20, help="回环候选的最小关键帧间隔")
    ap.add_argument("--sc-thresh", type=float, default=0.10, help="Scan Context 距离阈值(归一化占用率)")
    ap.add_argument("--ring-key-k", type=int, default=8, help="环键粗筛取最近 k 个候选")
    ap.add_argument("--truth-radius", type=float, default=3.0,
                    help="自检诊断用：真值间距小于该值就算真回环")
    ap.add_argument("--max-cand", type=int, default=2, help="每个关键帧最多验证几个候选")
    ap.add_argument("--icp-max-corr", type=float, default=0.35, help="ICP 关联距离 (m)")
    ap.add_argument("--icp-min-inlier", type=float, default=0.50, help="ICP 内点率下限")
    ap.add_argument("--icp-max-rmse", type=float, default=0.15, help="ICP RMSE 上限 (m)")
    ap.add_argument("--seq-check", type=int, default=1, help="序列一致性校验(1=开)")
    ap.add_argument("--seq-tol-t", type=float, default=1.0, help="序列校验：平移容差 (m)")
    ap.add_argument("--seq-tol-r", type=float, default=0.18, help="序列校验：旋转容差 (rad)")
    ap.add_argument("--odom-weight", type=float, default=1.0)
    ap.add_argument("--loop-weight", type=float, default=1.0)
    ap.add_argument("--pgo-iters", type=int, default=60)
    ap.add_argument("--voxel", type=float, default=0.1, help="输出地图体素 (m)")
    ap.add_argument("--stride", type=int, default=15, help="--from-merged 时的抽帧步长")
    ap.add_argument("--split-radius", type=float, default=20.0, help="--from-merged 的切块半径 (m)")
    ap.add_argument("--split-mode", choices=["nearest", "overlap"], default="nearest",
                    help="伪关键帧的点分配方式：nearest=每点只归最近关键帧(无重复)，overlap=范围内全要(有重复)")
    ap.add_argument("--src-voxel", type=float, default=0.3,
                    help="--from-merged 时先把源地图降到这个体素再切块（0=不降）")
    ap.add_argument("--max-kf", type=int, default=0, help="最多用多少个关键帧（0=不限）")
    a = ap.parse_args()

    if a.selftest:
        return selftest(a)
    if a.selftest_full:
        return selftest_full(a)
    if not a.dir and not a.from_merged:
        ap.print_help()
        return 1

    if a.dir:
        if a.out_dir is None:
            a.out_dir = a.dir
        kfs = load_keyframe_dir(a.dir, max_kf=a.max_kf)
        print("[1] 关键帧 %d 个（来自 %s）" % (len(kfs), a.dir))
    else:
        if not a.poses:
            ap.error("--from-merged 需要同时给 --poses")
        if a.out_dir is None:
            a.out_dir = os.path.dirname(os.path.abspath(a.from_merged))
        kfs = load_from_merged(a.from_merged, a.poses, radius=a.split_radius,
                               stride=a.stride, max_kf=a.max_kf, src_voxel=a.src_voxel,
                               split_mode_=a.split_mode)
    if len(kfs) < 3:
        print("!! 关键帧太少（%d），无法做回环" % len(kfs))
        return 1

    loops = detect_loops(kfs, a)
    old, new = build_and_optimize(kfs, loops, a)

    e_old = np.linalg.norm(old[-1][1] - old[0][1])
    e_new = np.linalg.norm(new[-1][1] - new[0][1])
    print("\n[结果] 首末位姿差: %.3f m -> %.3f m" % (e_old, e_new))

    # ---- 回环可信度判定：优化后回环残差还很大 = 约束互相矛盾（多半是假回环）----
    bad = False
    if loops:
        res = np.array([np.linalg.norm(edge_residual(new[i][0], new[i][1], new[j][0],
                                                   new[j][1], Rz, tz))
                        for (i, j, Rz, tz) in loops])
        med = float(np.median(res))
        disp = np.array([np.linalg.norm(new[k][1] - old[k][1]) for k in range(len(old))])
        print("[判定] 优化后回环残差: 中位 %.2f m / 最大 %.2f m；轨迹修正量: 中位 %.2f m / 最大 %.2f m"
              % (med, res.max(), np.median(disp), disp.max()))
        if med > 3.0:
            bad = True
            print("[判定] ⚠ 回环约束互相矛盾（中位残差 %.1f m），大概率是假回环。\n"
                  "       建议：不要用 map_optimized.ply，改用原始 map.ply；\n"
                  "       并收紧判据（--search-radius ≈ 2×实测漂移、--icp-min-inlier 0.75、\n"
                  "       --icp-max-rmse 0.12、--min-gap 20），或改走「明显重复经过」的路线。" % med)
        elif np.median(disp) < 0.02:
            print("[判定] 回环与里程计几乎一致，位姿图无实质修正（这趟漂移本来就小）。")
    else:
        print("[判定] 没有检到可信回环 —— 这趟路线可能没有真正重复经过的地方，"
              "或需要放宽 --sc-thresh / --search-radius。")

    if bad:
        print("       （仍然写出 optimized_poses.txt 供排查，但跳过 map_optimized 的重建）")
        kfs_dummy = kfs
        args_saved = a.out_dir
        a.out_dir = args_saved
        _write_poses_only(kfs, new, a)
        return 0
    write_outputs(kfs, old, new, a)
    return 0




# ============================================================================
# 完整链路自检：合成场景 + 合成关键帧点云 + 漂移轨迹 -> 回环 -> PGO
# ============================================================================
def make_synthetic_scene(rng):
    """一个 40x30 m 的矩形房间 + 若干盒子，作为"真实世界"。"""
    pts = []
    W, H, h = 40.0, 30.0, 3.0
    def wall(x0, y0, x1, y1):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) / 0.05)
        for s in np.linspace(0, 1, n):
            x, y = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s
            zs = np.linspace(0, h, 40)
            pts.append(np.c_[np.full(40, x), np.full(40, y), zs])
    wall(0, 0, W, 0); wall(0, H, W, H); wall(0, 0, 0, H); wall(W, 0, W, H)
    # 不对称地标：位置/尺寸都不同，保证每个位置的描述子有区分度
    for (cx, cy, sx, sy, sh) in [(6, 5, 3.0, 1.0, 2.2), (13, 9, 1.0, 5.0, 1.0),
                                 (20, 4, 4.0, 1.0, 2.6), (26, 12, 1.0, 6.0, 1.6),
                                 (33, 6, 2.5, 2.5, 2.0), (8, 18, 6.0, 1.0, 1.2),
                                 (17, 25, 2.0, 2.0, 2.4), (27, 19, 5.0, 1.0, 1.8),
                                 (35, 24, 1.0, 4.0, 2.1), (12, 13, 1.0, 3.0, 0.8)]:
        for (x0, y0, x1, y1) in [(cx-sx/2, cy-sy/2, cx+sx/2, cy-sy/2),
                                 (cx-sx/2, cy+sy/2, cx+sx/2, cy+sy/2),
                                 (cx-sx/2, cy-sy/2, cx-sx/2, cy+sy/2),
                                 (cx+sx/2, cy-sy/2, cx+sx/2, cy+sy/2)]:
            n = int(max(abs(x1-x0), abs(y1-y0))/0.05) + 2
            for s in np.linspace(0, 1, n):
                x, y = x0+(x1-x0)*s, y0+(y1-y0)*s
                zs = np.linspace(0, sh, 20)
                pts.append(np.c_[np.full(20, x), np.full(20, y), zs])
    scene = np.vstack(pts)
    return scene + rng.normal(0, 0.01, scene.shape)


def simulate_keyframes(scene, gt_poses, rng, max_r=25.0):
    """按真值位姿模拟 LiDAR：取视野内 (前向 120°、25 m) 的场景点，转到机体系。"""
    tree = cKDTree(scene[:, :2])
    out = []
    for (R, t) in gt_poses:
        idx = tree.query_ball_point(t[:2], max_r)
        p = scene[idx]
        # 只保留前向 + 竖直范围（近似 FOV）
        pb = (p - t) @ R
        fov = (pb[:, 0] > 0.5) & (np.abs(pb[:, 1]) < np.abs(pb[:, 0]) * 1.7) & (np.abs(pb[:, 2]) < 6)
        pb = pb[fov]
        if len(pb) < 100:
            continue
        if len(pb) > 3000:
            pb = pb[rng.choice(len(pb), 3000, replace=False)]
        ok = out.append
        ok({"body": pb + rng.normal(0, 0.02, pb.shape), "R": R, "t": t})
    return out


def selftest_full(args):
    """合成一个闭环，制造里程计漂移，然后走完整条 描述子->ICP->PGO 流水线。"""
    print("==== 完整链路自检：合成场景 + 合成关键帧 + 漂移轨迹 ====")
    rng = np.random.default_rng(7)
    scene = make_synthetic_scene(rng)
    print("  场景点数 %s" % format(len(scene), ","))

    # 真值轨迹：矩形环路走两圈 —— 第二圈会"回到同一地点、同朝向"，
    # 这正是回环检测要解决的场景（一圈只回到起点、朝向还差 90°，本来就不算回环）。
    laps = 2
    n_kf = 80
    per_lap = n_kf // laps
    sx, sy = 32.0, 22.0
    gt = []
    for k in range(per_lap * laps):
        s = (k % per_lap) / (per_lap - 1)
        if s < 0.25:
            x = 2 + (s / 0.25) * sx; y = 2.0; yaw = 0.0
        elif s < 0.5:
            u = (s - 0.25) / 0.25
            x = 2 + sx; y = 2 + u * sy; yaw = np.pi / 2
        elif s < 0.75:
            u = (s - 0.5) / 0.25
            x = 2 + sx - u * sx; y = 2 + sy; yaw = np.pi
        else:
            u = (s - 0.75) / 0.25
            x = 2.0; y = 2 + sy - u * sy; yaw = -np.pi / 2
        R = so3_exp(np.array([0, 0, yaw]))
        gt.append((R, np.array([x, y, 1.2])))
    kfs = simulate_keyframes(scene, gt, rng)
    print("  合成关键帧 %d 个" % len(kfs))

    # 人为制造里程计漂移：把真值相对运动加上"每步小偏置"再积分（这才是 LIO 的真实漂移形态：
    # 每一步的相对估计都有微小误差，逐步累积；相邻边之间是自洽的，所以回环能被优化掉）。
    odom = [(kfs[0]["R"].copy(), kfs[0]["t"].copy())]
    for k in range(1, len(kfs)):
        Rrel, trel = se3_mul(*se3_inv(kfs[k - 1]["R"], kfs[k - 1]["t"]),
                             kfs[k]["R"], kfs[k]["t"])
        trel = trel * 1.001                                # 0.1% 尺度偏差
        Rrel = Rrel @ so3_exp(np.array([0, 0, np.radians(0.20)]))   # 每步 0.2° 偏航偏差
        Rb, tb = se3_mul(*odom[-1], Rrel, trel)
        odom.append((Rb, tb))
    # 关键帧自身位姿换成漂移后的（ICP 只用机体系点云，与位姿无关）
    for k, kf in enumerate(kfs):
        kf["R"], kf["t"] = odom[k][0].copy(), odom[k][1].copy()

    e_before = np.linalg.norm(odom[-1][1] - odom[0][1])
    print("  里程计首末位姿差: %.2f m" % e_before)

    gt_pos = np.array([g[1] for g in gt[:len(kfs)]])
    loops = detect_loops(kfs, args, gt_pos=gt_pos)
    old, new = build_and_optimize(kfs, loops, args)
    e_after = np.linalg.norm(new[-1][1] - new[0][1])
    # 回环约束真正该修的是"同一地点重复经过"的偏差；相对真值的整体误差还包含
    # 第一圈自身的累积漂移（没有绝对参考，位姿图修不了，节点0就是基准）。
    m = len(kfs) // 2
    pair_odom = np.mean([np.linalg.norm(odom[i + m][1] - odom[i][1]) for i in range(m)])
    pair_pgo = np.mean([np.linalg.norm(new[i + m][1] - new[i][1]) for i in range(m)])

    print("\n[结果] 首末位姿差: %.2f m -> %.2f m" % (e_before, e_after))
    print("       两圈同地点偏差: %.2f m -> %.2f m（真值应为 0）" % (pair_odom, pair_pgo))
    ok = (len(loops) > 0) and (pair_pgo < pair_odom * 0.3) and (e_after < e_before)
    print("       自检结果: %s" % ("通过 ✓" if ok else "未通过 ✗"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
