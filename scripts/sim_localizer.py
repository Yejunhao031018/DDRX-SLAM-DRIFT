#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯离线「定位算法仿真器」：不依赖 ROS / 车机 / 真实 bag，验证 map_localizer 的
配准数学本身是否成立。

为什么需要它（也是之前两次失败的教训）：
  * 直接把先验地图的子集当扫描喂给配准 = 「自匹配」——扫描点本来就在地图里，
    inlier 必然 ≈1.0、误差必然 ≈0，什么都验证不了（旧 offline_reg.py 就是这么退化的）。
  * 真实验证必须让「扫描」独立于「地图 KD-tree」：从地图表面做 **raycast**（像真雷达
    一样只看到最近表面、有遮挡），再加传感器噪声，才是真·观测。
  * LIO 里程（T_cb）会漂，仿真要注入漂移，才能验证「配准能否把漂移拉回、滤波器能否
    不抖、丢定位能否被识别」（这是用户真正关心的）。

仿真数据流（完全复用 map_localizer 的真实数学，不重写算法）：
  真值轨迹 (map 系)  ──raycast──▶  camera_init 系扫描点（含噪声）
       │                              │
       └─注入里程漂移─▶ T_cb           │
                                      ▼
            T0 = T_gt_map_camera_init @ inv(T_cb)   （带误差的初值）
                                      │
                    correlative_multiscale_align + PoseFilter3DOF  （真实匹配器）
                                      ▼
                        估计 T_map_camera_init ──▶ 位姿误差 / inlier / rms / 状态

坐标系约定（与 map_localizer.on_scan 完全一致）：
  * 扫描 pts 在 camera_init 系（LIO 世界系）。
  * T = T_map_camera_init（近常量，配准要估计的量）。
  * 车身位姿 T_body = T @ T_cb。
  * 真值轨迹在 map 系给定；camera_init 系里扫描点 = inv(T_cb) @ 真值地图点。

用法：
  python3 scripts/sim_localizer.py --dir map/map_1119_yjh_v4 --route loop
  python3 scripts/sim_localizer.py --dir map/map_1119_yjh_v4 --route loop --frames 120 --out docs/viz/sim_loop.png
  python3 scripts/sim_localizer.py --selftest     # 合成地图，跑全套场景，检查预期

场景（--scenario）：
  track    正常跟踪（真值轨迹 + 里程漂移）→ 看误差是否被压住、不抖
  noise    加大雷达噪声/丢点 → 看鲁棒性
  drift    加大 LIO 里程漂移 → 看配准能否拉回
  startup  初值偏差大（模拟手动放点偏 1~2m）→ 看能否收敛
  outmap   走到地图覆盖范围外 → 看是否报 OUT_OF_MAP（红线：不许输出伪位姿）
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np

# 复用真实算法实现（顶层不 import rospy，可脱离 ROS）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "lidar_localization", "scripts"))
import map_localizer as M  # noqa: E402

from scipy.spatial import cKDTree  # noqa: E402

FIELDS_DTYPE = {"F": {4: "f4", 8: "f8"}, "I": {1: "i1", 2: "i2", 4: "i4", 8: "i8"},
                "U": {1: "u1", 2: "u2", 4: "u4", 8: "u8"}}


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# 地图读取（支持任意字段 PCD）
# --------------------------------------------------------------------------- #
def read_any_pcd_xyz(path):
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("PCD 头部不完整")
            text = line.decode("ascii", "replace").strip()
            if not text or text.startswith("#"):
                continue
            key, _, value = text.partition(" ")
            header[key.upper()] = value
            if key.upper() == "DATA":
                dtype_str = value.strip().lower()
                break
        if dtype_str != "binary":
            raise RuntimeError("仅支持 binary PCD")
        fields = header["FIELDS"].split()
        sizes = [int(x) for x in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(c) for c in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        n = int(header["POINTS"])
        dt = np.dtype([(nm, FIELDS_DTYPE[t][s], (c,) if c > 1 else ())
                       for nm, t, s, c in zip(fields, types, sizes, counts)])
        raw = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    return xyz


# --------------------------------------------------------------------------- #
# 从地图 raycast 生成「camera_init 系」扫描点（独立于配准 KD-tree，避免自匹配）
# --------------------------------------------------------------------------- #
def sensor_scan(map_pts, tree, p_sensor_map, yaw_map, max_range=40.0,
                n_az=360, vfov_half=6.0, noise=0.03, drop=0.1, rng=None):
    """在 map 系里从 p_sensor_map（车顶/雷达位置）、朝 yaw_map 方向做水平 360° raycast。

    返回 map 系下的「观测点」（带噪声、遮挡、丢点）。调用方再转 camera_init 系。
    """
    if rng is None:
        rng = np.random.RandomState(0)
    idx = tree.query_ball_point(p_sensor_map, max_range)
    if len(idx) < 50:
        return np.zeros((0, 3))
    P = map_pts[idx]
    rel = P - p_sensor_map
    # 相对传感器航向的方位角（yaw 只用于旋转，不影响距离分布，但便于遮挡分箱）
    az = np.arctan2(rel[:, 1], rel[:, 0])
    # 限制竖直视场（模拟雷达上下有限）
    vz = rel[:, 2]
    keep_v = np.abs(vz) < vfov_half
    rel, az, Pk = rel[keep_v], az[keep_v], P[keep_v]
    if len(Pk) < 50:
        return np.zeros((0, 3))
    rng_h = np.linalg.norm(rel[:, :2], axis=1)
    binid = ((az + np.pi) / (2 * np.pi) * n_az).astype(int) % n_az
    # 每个方位 bin 取最近点（遮挡语义）
    order = np.lexsort((rng_h, binid))
    bs = binid[order]
    first = np.ones(len(bs), bool)
    first[1:] = bs[1:] != bs[:-1]
    sel = order[first]
    pts = Pk[sel].copy()
    # 丢点：模拟反射率低/远处漏检
    if drop > 0:
        m = rng.rand(len(pts)) > drop
        pts = pts[m]
    # 距离噪声
    if noise > 0 and len(pts):
        d = np.linalg.norm(pts - p_sensor_map, axis=1, keepdims=True)
        dirv = (pts - p_sensor_map) / np.maximum(d, 1e-6)
        pts = pts + dirv * rng.normal(0, noise, (len(pts), 1))
    return pts


# --------------------------------------------------------------------------- #
# 真值轨迹：从建图轨迹抽稀，或合成
# --------------------------------------------------------------------------- #
def route_from_poses(poses_path, n_frames, stride_frac=1.0):
    P = np.loadtxt(poses_path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    xy = P[:, 1:3]
    yaw = np.array([_yaw_from_quat(q) for q in P[:, 4:8]])
    n = len(xy)
    step = max(1, int(round(n / max(1, n_frames))))
    sel = np.arange(0, n, step)[:n_frames]
    return xy[sel], yaw[sel], P[sel, 0] - P[sel[0], 0]


def _yaw_from_quat(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def make_loop_route(center=(5.0, -40.0), size=(40.0, 40.0), n_frames=120):
    """合成一个矩形闭环回路（在 map 系里，围绕一个已知有地图覆盖的区域）。"""
    cx, cy = center
    hx, hy = size[0] / 2.0, size[1] / 2.0
    corners = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy],
                        [cx + hx, cy + hy], [cx - hx, cy + hy], [cx - hx, cy - hy]])
    seg = np.diff(corners, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    tot = seglen.sum()
    s = np.linspace(0, tot, n_frames, endpoint=False)
    xy = np.zeros((n_frames, 2))
    yaw = np.zeros(n_frames)
    acc = 0.0
    for i in range(n_frames):
        # 找所在边
        tt = s[i]
        j = 0
        while j < len(seglen) and tt > seglen[j]:
            tt -= seglen[j]; j += 1
        j = min(j, len(seglen) - 1)
        frac = tt / max(seglen[j], 1e-6)
        xy[i] = corners[j] + frac * seg[j]
        yaw[i] = math.atan2(seg[j, 1], seg[j, 0])
    return xy, yaw, s


# --------------------------------------------------------------------------- #
# 仿真核心：逐帧 raycast → 注入漂移 → 真实匹配 → 滤波器 → 对比真值
# --------------------------------------------------------------------------- #
def run_sim(map_pts, tree, map_normals, xy_gt, yaw_gt, *, noise=0.03, drop=0.1,
            odom_drift_gyro=0.0008, odom_drift_trans=0.01, sensor_z=0.0,
            scan_voxel=0.0, startup_err=0.0, startup_yaw_deg=0.0,
            max_range=40.0, use_filter=True, constrain_3dof=True,
            corr=(2.5, 0.5), corr_yaw=(10.0, 2.5), fine=(0.4, 30),
            world_pts=None, world_tree=None,
            good_inlier=0.55, out_of_map_inlier=0.55, max_rms=0.25,
            verbose=True):
    """world_pts/world_tree：真实世界的几何（观测 raycast 来源）。

    刻意与 map_pts/tree（先验地图，配准目标）分离：物理上"地里有什么"和
    "图里记了什么"是两回事。world 缺省时退化为 map（第①类自洽测试）；
    给 world 时才能测"出图/地图缺结构 → 必须拒绝"这条红线。
    """
    if world_tree is None:
        world_tree = tree
    if world_pts is None:
        world_pts = map_pts
    n = len(xy_gt)
    rng = np.random.RandomState(42)

    # 真值：T_map_camera_init 恒定。取 T_gt = 单位阵（camera_init 起点与 map 对齐）。
    # 物理关系（与 on_scan 一致）：
    #   B_gt         = 真值车身位姿（map 系）
    #   E_i          = LIO 世界系相对 map 的累积漂移（map 系刚体扰动，随帧增长）
    #   T_cb_noisy   = E_i @ inv(T_gt) @ B_gt        （LIO 里程，含漂移）
    #   scan_ci      = E_i @ obs_map                  （观测点被漂移系带到 camera_init 系）
    # 配准找 T 使 T @ scan_ci ≈ obs_map → T ≈ inv(E_i)，则
    #   B_est = T @ T_cb_noisy = inv(E_i) @ E_i @ B_gt = B_gt   （漂移被配准抵消）
    drift_yaw = 0.0
    drift_xy = np.zeros(2)

    # state：初始 T 估计（可带 startup 误差）
    T_est = M.t_identity()
    if startup_err > 0 or startup_yaw_deg != 0:
        T_est = M.T_from_rt(M.rot_z(startup_yaw_deg),
                            [startup_err, -startup_err * 0.5, 0.0])
    kf = M.PoseFilter3DOF([T_est[0, 3], T_est[1, 3], math.degrees(M.yaw_of(T_est))]) \
        if use_filter else None

    rec = {"t": [], "err_xy": [], "err_yaw": [], "inlier": [], "rms": [],
           "est_xy": [], "gt_xy": [], "label": [], "accepted": [], "published": [],
           "obs_support": []}

    for i in range(n):
        p_sensor = np.array([xy_gt[i, 0], xy_gt[i, 1], sensor_z])
        # 1) 真实观测（map 系，独立 raycast —— 不是地图子集，避免自匹配）
        obs_map = sensor_scan(world_pts, world_tree, p_sensor, yaw_gt[i],
                              max_range=max_range, noise=noise, drop=drop, rng=rng)
        if len(obs_map) < 80:
            continue
        # 2) 真值车身位姿 B_gt 与 LIO 漂移 E_i
        B_gt = M.T_from_rt(M.rot_z(math.degrees(yaw_gt[i])),
                           [xy_gt[i, 0], xy_gt[i, 1], sensor_z])
        drift_yaw += rng.normal(0, odom_drift_gyro)
        drift_xy += rng.normal(0, odom_drift_trans, 2)
        E_i = M.T_from_rt(M.rot_z(math.degrees(drift_yaw)),
                          [drift_xy[0], drift_xy[1], 0.0])
        # 3) LIO 里程（含漂移）与 camera_init 系扫描
        T_cb_noisy = M.compose(E_i, B_gt)             # T_gt=I → E_i @ B_gt
        scan_ci = M.transform_pts(E_i, obs_map)       # 世界被漂移系带过去
        if scan_voxel > 0:
            scan_ci = M.voxel_downsample(scan_ci, scan_voxel)
        if len(scan_ci) < 80:
            continue
        # 4) 真实匹配器
        T_new, inlier, rms, score, score0 = M.correlative_multiscale_align(
            scan_ci, map_pts, map_normals, tree, T_est,
            corr=corr, corr_yaw=corr_yaw, fine=fine,
            constrain_3dof=constrain_3dof)
        # 4b) 门控（与 map_localizer 一致）：rms 粗筛 + inlier 主判据
        #     TRACKING : inlier>=good_inlier 且 rms<max_rms  → 更新滤波器、发布
        #     DEGRADED : inlier>=out_of_map_inlier          → 冻结 T、仍发布
        #     OUT_OF_MAP: 否则                              → 不发布（红线：不输出伪位姿）
        if rms > max_rms or inlier < out_of_map_inlier:
            label = "OUT_OF_MAP"
        elif inlier >= good_inlier:
            label = "TRACKING"
        else:
            label = "DEGRADED"
        publish = label != "OUT_OF_MAP"
        # 5) 滤波器：只喂可信观测（OUT_OF_MAP 不污染滤波器）
        accepted = False
        if publish:
            if use_filter and kf is not None:
                r_trans = max(rms, 0.05) ** 2
                r_yaw = max(1.0, (1.0 - inlier) * 8.0) ** 2
                z = [T_new[0, 3], T_new[1, 3], math.degrees(M.yaw_of(T_new))]
                if kf.update(z, r_trans, r_yaw):
                    x = kf.x
                    T_est = M.T_from_rt(M.rot_z(x[2]), [x[0], x[1], T_est[2, 3]])
                    accepted = True
                else:
                    kf.soften()
                    accepted = False
            else:
                T_est = T_new
                accepted = True
        # 6) 指标：估计车身位姿 vs 真值（OUT_OF_MAP 时不发布，指标记为里程推算误差）
        T_body = M.compose(T_est, T_cb_noisy)
        exy = float(np.linalg.norm(T_body[:2, 3] - xy_gt[i]))
        eyaw = abs(math.degrees(_wrap_pi(math.atan2(T_body[1, 0], T_body[0, 0]) - yaw_gt[i])))
        rec["t"].append(i)
        rec["err_xy"].append(exy)
        rec["err_yaw"].append(eyaw)
        rec["inlier"].append(inlier)
        rec["rms"].append(rms)
        rec["est_xy"].append(T_body[:2, 3].copy())
        rec["gt_xy"].append(xy_gt[i].copy())
        rec["label"].append(label)
        rec["accepted"].append(accepted)
        rec["published"].append(publish)
        # 观测点在图内的支持率：d_obs→map < 2m 的比例（图外帧应≈0）
        d_om, _ = tree.query(obs_map)
        rec["obs_support"].append(float((d_om < 2.0).mean()))
        if verbose and i % max(1, n // 10) == 0:
            print("  [%3d/%3d] xy_err=%.3f yaw_err=%.2f inlier=%.2f rms=%.3f %s"
                  % (i, n, exy, eyaw, inlier, rms, label))
    for k in rec:
        if isinstance(rec[k], list) and rec[k] and isinstance(rec[k][0], np.ndarray):
            rec[k] = np.array(rec[k])
        elif isinstance(rec[k], list):
            rec[k] = np.array(rec[k])
    return rec


# --------------------------------------------------------------------------- #
# 合成地图（--selftest）：已知几何，验证数值预期
# --------------------------------------------------------------------------- #
def make_room(center=(0.0, 0.0), size=30.0, n_posts=4, seed=0):
    """一个矩形房间：四面墙 + 内部立柱（足够 360° raycast 有结构）。"""
    rng = np.random.RandomState(seed)
    cx, cy = center
    h = size / 2.0
    pts = []
    for t in np.linspace(-h, h, 300):
        for z in np.linspace(-1, 3, 40):
            pts += [[cx + t, cy - h, z], [cx + t, cy + h, z],
                    [cx - h, cy + t, z], [cx + h, cy + t, z]]
    for _ in range(n_posts):
        px, py = cx + rng.uniform(-h / 2, h / 2), cy + rng.uniform(-h / 2, h / 2)
        rr = rng.uniform(0.5, 1.5)
        for a in np.linspace(0, 2 * np.pi, 60):
            for z in np.linspace(-1, 3, 15):
                pts.append([px + rr * math.cos(a), py + rr * math.sin(a), z])
    return np.array(pts, dtype=np.float64)


def make_synthetic_map(n_walls=6, size=60.0):
    """合成地图：一个大房间 + 若干立柱。"""
    return make_room(center=(0, 0), size=size, n_posts=n_walls, seed=0)


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def plot_rec(rec, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    t = rec["t"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 11), dpi=105)
    ax = ax.ravel()
    # ① 轨迹 vs 真值
    if len(rec["est_xy"]):
        ax[0].plot(rec["gt_xy"][:, 0], rec["gt_xy"][:, 1], "-", c="tab:blue", lw=2, label="真值")
        ax[0].plot(rec["est_xy"][:, 0], rec["est_xy"][:, 1], "--", c="tab:red", lw=1.5, label="估计")
        ax[0].set_aspect("equal")
    ax[0].set_title("① 估计轨迹 vs 真值")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    # ② 误差曲线
    if len(t):
        ax[1].plot(t, rec["err_xy"], c="tab:purple", label="xy 误差 (m)")
        ax[1].set_ylabel("m"); ax[1].set_xlabel("frame")
        ax[1].set_title("② 位置误差")
        ax1b = ax[1].twinx()
        ax1b.plot(t, rec["err_yaw"], c="tab:orange", alpha=0.7, label="yaw 误差 (°)")
        ax1b.set_ylabel("deg")
        ax[1].grid(alpha=0.3)
        ax[1].legend(loc="upper left"); ax1b.legend(loc="upper right")

    # ③ inlier / rms
    if len(t):
        ax[2].plot(t, rec["inlier"], c="tab:green", label="inlier")
        ax[2].axhline(0.55, ls=":", c="r", label="out_of_map 0.55")
        ax[2].set_ylim(0, 1.02)
        ax[2].set_ylabel("inlier"); ax[2].set_xlabel("frame")
        ax2b = ax[2].twinx()
        ax2b.plot(t, rec["rms"], c="tab:brown", alpha=0.7, label="rms (m)")
        ax2b.set_ylabel("m")
        ax[2].set_title("③ 配准质量 inlier / rms")
        ax[2].legend(loc="lower left"); ax2b.legend(loc="lower right")

    # ④ 数值摘要
    ax[3].axis("off")
    if len(t):
        lines = [
            "帧数 : %d" % len(t),
            "xy 误差: 中位 %.3f m / p95 %.3f m / 最大 %.3f m" % (
                np.median(rec["err_xy"]), np.percentile(rec["err_xy"], 95), rec["err_xy"].max()),
            "yaw误差: 中位 %.2f° / p95 %.2f° / 最大 %.2f°" % (
                np.median(rec["err_yaw"]), np.percentile(rec["err_yaw"], 95), rec["err_yaw"].max()),
            "inlier : 中位 %.3f / 最小 %.3f" % (np.median(rec["inlier"]), rec["inlier"].min()),
            "rms    : 中位 %.3f m / 最大 %.3f m" % (np.median(rec["rms"]), rec["rms"].max()),
            "门控接受: %d / %d" % (int(rec["accepted"].sum()), len(rec["accepted"])),
            "",
            "判据：xy 中位 ≤0.15m、p95 ≤0.5m、无大幅抖动 = 跟踪可用",
        ]
        ax[3].text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=11,
                   transform=ax[3].transAxes)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=110)
    print("已保存:", out)


# --------------------------------------------------------------------------- #
def load_map_and_tree(d, voxel=0.25):
    pcd = os.path.join(d, "all_downsampled_points.pcd")
    if not os.path.exists(pcd):
        for f in sorted(os.listdir(d)):
            if f.endswith(".pcd"):
                pcd = os.path.join(d, f); break
    raw = read_any_pcd_xyz(pcd)
    pts = M.voxel_downsample(raw, voxel) if voxel > 0 else raw
    tree = cKDTree(pts)
    t0 = time.time()
    print("地图: %d -> %d 点，KD-tree 就绪；估算法向..." % (len(raw), len(pts)))
    normals, _ = M.estimate_features(pts, k=10)
    print("法向就绪（%.1fs）" % (time.time() - t0))
    return pts, tree, normals


def selftest():
    ok = True
    print("===== 合成地图自检 =====\n--- 场景A：图内跟踪（观测来自地图本身）---")
    map_pts = make_synthetic_map()
    tree = cKDTree(map_pts)
    map_normals, _ = M.estimate_features(map_pts, k=10)
    print("法向估计就绪 %d" % len(map_normals))
    # 合成一个在同房间里的闭环路线
    xy, yaw, _ = make_loop_route(center=(0, 0), size=(30, 30), n_frames=80)
    print("合成地图 %d 点，路线 %d 帧" % (len(map_pts), len(xy)))
    t0 = time.time()
    rec = run_sim(map_pts, tree, map_normals, xy, yaw, noise=0.02, drop=0.05,
                  odom_drift_gyro=0.0005, odom_drift_trans=0.005,
                  constrain_3dof=True, corr=(2.0, 0.5), corr_yaw=(10.0, 2.5),
                  verbose=True)
    dt = time.time() - t0
    if len(rec["err_xy"]):
        med = np.median(rec["err_xy"]); p95 = np.percentile(rec["err_xy"], 95)
        print("\n[场景A] xy 中位 %.3f m, p95 %.3f m, 用时 %.1fs" % (med, p95, dt))
        if med > 0.20:
            print("  ✗ xy 中位误差 > 0.20m（合成理想场景不该这么差）"); ok = False
        if np.median(rec["inlier"]) < 0.7:
            print("  ✗ inlier 中位 < 0.7（理想场景应更高）"); ok = False
    else:
        print("  ✗ 无有效帧"); ok = False

    # 场景B：红线测试 —— 车开进「先验图里没有」的新房间，必须被门控拒绝
    print("\n--- 场景B：出图必须拒绝（红线）---")
    ghost = make_room(center=(0.0, -120.0), size=30.0, n_posts=3, seed=7)
    world_pts = np.vstack([map_pts, ghost])
    world_tree = cKDTree(world_pts)
    # 后 1/3 帧直线开进 ghost 房间中心（真正离开地图覆盖）
    xy2 = xy.copy()
    k = len(xy2) * 2 // 3
    xy2[k:, 0] = np.linspace(xy2[k, 0], 0.0, len(xy2) - k)
    xy2[k:, 1] = np.linspace(xy2[k, 1], -120.0, len(xy2) - k)
    rec2 = run_sim(map_pts, tree, map_normals, xy2, yaw,
                   world_pts=world_pts, world_tree=world_tree,
                   noise=0.02, drop=0.05, constrain_3dof=True,
                   corr=(2.0, 0.5), corr_yaw=(10.0, 2.5), verbose=False)
    if len(rec2["inlier"]):
        sup = rec2["obs_support"]
        # "真·图外帧" = 观测点落在图内(<2m)的比例 < 10%（视野里基本没有地图）
        outside = sup < 0.10
        n_out = int(outside.sum())
        pub_out = rec2["published"][outside]
        print("[场景B] 真图外帧 %d 个：被拒 %d/%d，发布率 %.0f%%"
              % (n_out, int((~pub_out).sum()), n_out,
                 100 * pub_out.mean() if n_out else 0))
        if n_out < 5:
            print("  ✗ 图外帧太少(%d)，场景构造无效" % n_out); ok = False
        elif pub_out.mean() > 0.05:
            print("  ✗ 图外帧发布率 %.0f%% > 5%%，红线失守（输出了伪位姿）"
                  % (100 * pub_out.mean())); ok = False
        else:
            print("  ✓ 图外帧发布率 %.0f%%，红线守住（不输出伪位姿）" % (100 * pub_out.mean()))
    else:
        print("  ✗ 场景B 无有效帧"); ok = False

    print("\n自检:", "通过 ✓" if ok else "失败 ✗")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="地图目录（含 all_downsampled_points.pcd + lidar_poses.txt）")
    ap.add_argument("--route", default="loop", choices=["loop", "poses"],
                    help="路线：loop=合成闭环（用地图已知覆盖区）；poses=从 lidar_poses 抽稀")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--scenario", default="track",
                    choices=["track", "noise", "drift", "startup", "outmap"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    if not a.dir:
        ap.error("需要 --dir（或 --selftest）")
    map_pts, tree, map_normals = load_map_and_tree(a.dir)

    if a.route == "poses":
        poses = os.path.join(a.dir, "lidar_poses.txt")
        xy, yaw, _ = route_from_poses(poses, a.frames)
    else:
        # 用地图里有覆盖的区域做闭环（起点附近 (5,-0.5) 有 3749 点那一片）
        xy, yaw, _ = make_loop_route(center=(5.0, -30.0), size=(40.0, 40.0),
                                    n_frames=a.frames)

    params = dict(noise=0.03, drop=0.1, odom_drift_gyro=0.0008,
                  odom_drift_trans=0.01, constrain_3dof=True)
    title = "仿真：%s / %s" % (os.path.basename(os.path.normpath(a.dir)), a.scenario)
    world_pts, world_tree = None, None

    if a.scenario == "noise":
        params.update(noise=0.10, drop=0.35)
        title += "（大噪声/丢点）"
    elif a.scenario == "drift":
        params.update(odom_drift_gyro=0.006, odom_drift_trans=0.04)
        title += "（大里程漂移）"
    elif a.scenario == "startup":
        params.update(startup_err=1.5, startup_yaw_deg=8.0)
        title += "（初值偏 1.5m/8°）"
    elif a.scenario == "outmap":
        # 真世界 = 先验地图 + 一段地图**没记录**的新房间（车开进去看到的真结构
        # 图里没有 → 应当配不上 → 必须报 OUT_OF_MAP，而不许输出伪位姿）。
        # 把新房间放在地图 z 轴延伸处并让后半段路线开过去。
        ghost = make_room(center=(5.0, -170.0), size=30.0, n_posts=3, seed=7)
        world_pts = np.vstack([map_pts, ghost])
        world_tree = cKDTree(world_pts)
        xy2 = xy.copy()
        xy2[len(xy2) // 2:, 1] = -170.0 + (xy2[len(xy2) // 2:, 1] % 20.0) - 10.0
        xy = xy2
        title += "（后半段开进图外新区）"

    rec = run_sim(map_pts, tree, map_normals, xy, yaw,
                  world_pts=world_pts, world_tree=world_tree, **params)
    out = a.out or os.path.join("docs", "viz", "sim_%s.png" % a.scenario)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plot_rec(rec, out, title)

    # 控制台摘要
    if len(rec["err_xy"]):
        pub = rec["published"]
        print("\n===== 摘要 (%s) =====" % a.scenario)
        if pub.any():
            e = rec["err_xy"][pub]
            print("xy 误差(已发布帧) 中位 %.3f / p95 %.3f / max %.3f m"
                  % (np.median(e), np.percentile(e, 95), e.max()))
        print("yaw 误差 中位 %.2f / p95 %.2f °"
              % (np.median(rec["err_yaw"]), np.percentile(rec["err_yaw"], 95)))
        print("inlier   中位 %.3f / min %.3f"
              % (np.median(rec["inlier"]), rec["inlier"].min()))
        from collections import Counter
        print("状态分布 : %s" % dict(Counter(rec["label"])))
        print("发布率   : %.0f%% (%d/%d)" % (100.0 * pub.mean(), int(pub.sum()), len(pub)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
