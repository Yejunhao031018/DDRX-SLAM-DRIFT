#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""建图结果「一站式」质检截图：地图点云 + LIO 轨迹 + GPS(0x601) 真值叠加 + IMU 姿态。

背景 / 为什么要有它：
  纯 LIO 建图没有任何绝对参考，xy 好、z 会漂；GPS 能当真值把"地图到底准不准"
  量化出来，IMU 能看出建图期间姿态是否平稳、有没有异常抖动。把这三样画到一张
  图上，一次就能判断「这张图能不能拿来定位」，不用来回切工具。

输出（单张多面板 PNG）：
  ① 俯视图 X-Y   : 地图点云(按 z 上色) + 建图轨迹 + GPS 投到 map 系后的轨迹(绿虚线)
  ② 侧视图 X-Z   : 地图点云 + 轨迹 z（看地形/漂移；z 漂会在这里一眼看出来）
  ③ 姿态         : roll/pitch（来自 IMU 或轨迹四元数）
  ④ GPS 对齐     : ENU 轨迹 vs map 轨迹散点 + 残差，右上角标拟合参数(n/rms/yaw)
  ⑤ 数值摘要     : 路程/回环/z 范围/GPS 残差/航向残差，直接给结论

GPS 对齐口径与定位节点 `map_localizer._fit_gnss` 完全一致（复用 gnss_align.py）：
  p_map = R(yaw)·p_enu + t，并学习 GPS 航向约定(sign/bias)。

用法：
  # 只画地图 + 轨迹 + IMU（现在就能跑，现有 map_1119 没有 GPS）
  python3 scripts/map_result_panel.py --dir map/map_1119_yjh_v4 \
      --imu src/FAST-LIVO2/Log/imu.txt --out docs/viz/panel_v4.png

  # 下次建图：同时给了 GPS(0x601 candump) 就会自动叠加并给残差
  python3 scripts/map_result_panel.py --dir map/map_1210_outdoor \
      --gps /dev/shm/can0_601.log --imu /dev/shm/fastlivo_imu.txt \
      --out docs/viz/panel_1210.png

  # 自检：用现有轨迹反推一份"合成 GPS"，验证整条对齐链能原样复原
  python3 scripts/map_result_panel.py --dir map/map_1119_yjh_v4 --selftest

依赖：numpy / scipy / matplotlib（本机已有）。
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_align as G  # noqa: E402

FIELDS_DTYPE = {
    "F": {4: "f4", 8: "f8"},
    "I": {1: "i1", 2: "i2", 4: "i4", 8: "i8"},
    "U": {1: "u1", 2: "u2", 4: "u4", 8: "u8"},
}


# --------------------------------------------------------------------------- #
# 读 PCD（支持任意字段，只取 xyz）
# --------------------------------------------------------------------------- #
def read_pcd_xyz(path):
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("PCD 头部不完整: %s" % path)
            text = line.decode("ascii", "replace").strip()
            if not text or text.startswith("#"):
                continue
            key, _, value = text.partition(" ")
            header[key.upper()] = value
            if key.upper() == "DATA":
                dtype_str = value.strip().lower()
                break
        if dtype_str != "binary":
            raise RuntimeError("仅支持 DATA binary PCD（当前 %s）" % dtype_str)
        fields = header["FIELDS"].split()
        sizes = [int(s) for s in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(c) for c in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        n = int(header["POINTS"])
        dt = np.dtype([(nm, FIELDS_DTYPE[t][s], (c,) if c > 1 else ())
                       for nm, t, s, c in zip(fields, types, sizes, counts)])
        raw = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    return xyz


def quat_to_yaw(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_rp(q):
    """四元数 -> (roll, pitch) 度。"""
    x, y, z, w = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


def voxel_ds(pts, vs):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / vs).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


# --------------------------------------------------------------------------- #
# 找输入文件
# --------------------------------------------------------------------------- #
def locate_inputs(d):
    """在 --dir 下自动找 pcd / 轨迹 / imu。"""
    pcd = None
    for cand in ("map_optimized.pcd", "all_downsampled_points.pcd",
                 "all_raw_points.pcd", "map.ply"):
        p = os.path.join(d, cand)
        if os.path.exists(p):
            pcd = p
            break
    if pcd is None:
        # 退一步：目录里任意 pcd
        for f in sorted(os.listdir(d)):
            if f.endswith(".pcd"):
                pcd = os.path.join(d, f)
                break
    poses = os.path.join(d, "lidar_poses.txt")
    if not os.path.exists(poses):
        poses = os.path.join(d, "optimized_poses.txt")
    if not os.path.exists(poses):
        poses = None
    return pcd, poses


# --------------------------------------------------------------------------- #
# GPS 配对：按时间戳把 GPS 样本与轨迹位姿配成 (ENU, map, yaw_gps, yaw_map)
# --------------------------------------------------------------------------- #
def pair_gps_to_traj(gps_rows, t_pose, xy_pose, yaw_pose, tol=0.5, min_move=1.5):
    """返回 pairs=[(p_enu(2,), p_map(2,), yaw_gps, yaw_map), ...]。

    只保留"有运动"的配对（相邻 GPS 位置差 > min_move），因为停车时 GPS 航向是噪声、
    位置也扎堆，会让刚体拟合退化。
    """
    if not gps_rows or t_pose is None or len(t_pose) == 0:
        return []
    gt = np.array([r[0] for r in gps_rows], dtype=np.float64)
    if np.all(np.isnan(gt)):
        return []                       # 无时间戳，无法配对
    order = np.argsort(t_pose)
    tp = t_pose[order]
    xp = xy_pose[order]
    yp = yaw_pose[order]
    pairs = []
    last_gp = None
    for r in gps_rows:
        tg = r[0]
        if tg is None or not np.isfinite(tg):
            continue
        j = int(np.searchsorted(tp, tg))
        best = None
        for jj in (j - 1, j):
            if 0 <= jj < len(tp):
                dt = abs(tp[jj] - tg)
                if best is None or dt < best[0]:
                    best = (dt, jj)
        if best is None or best[0] > tol:
            continue
        gp = np.array([r[1], r[2]], dtype=np.float64)
        if last_gp is not None and np.linalg.norm(gp - last_gp) < min_move:
            continue
        last_gp = gp
        yaw_g = math.radians(r[3])       # 0x601 H 单位=度
        pairs.append((gp, xp[best[1]].copy(), float(yaw_g), float(yp[best[1]])))
    return pairs


def make_synthetic_gps(poses, seed=0, noise=0.4, gap=0.2):
    """自检用：把轨迹反推成一份带噪声的 ENU + 假 candump 行，验证对齐能复原。

    取 map->ENU 为已知刚体（yaw=-25°, t=(300,-180)），逆变换轨迹点得 ENU，
    加高斯噪声，再按 gap 秒抽稀，模拟 GPS 采样率。
    """
    t = poses[:, 0]
    xy = poses[:, 1:3]
    yaw = np.array([quat_to_yaw(q) for q in poses[:, 4:8]])
    yaw_e2m = math.radians(-25.0)
    R = np.array([[math.cos(yaw_e2m), -math.sin(yaw_e2m)],
                  [math.sin(yaw_e2m), math.cos(yaw_e2m)]])
    t_e2m = np.array([300.0, -180.0])
    # map = R·enu + t  =>  enu = R^T·(map - t)
    enu = (xy - t_e2m).dot(R)
    rng = np.random.RandomState(seed)
    enu = enu + rng.normal(0, noise, enu.shape)
    rows = []
    last_t = -1e9
    for i in range(len(t)):
        if t[i] - last_t < gap:
            continue
        last_t = t[i]
        # GPS 航向 = 该点 map 航向按已知约定映射回"度"，故意混入小噪声
        yaw_map = yaw[i]
        # 约定：yaw_gps(度) 满足 yaw_map = sign*rad(yaw_gps)+bias；取 sign=+1,bias=0
        yaw_gps_deg = math.degrees(yaw_map) + rng.normal(0, 1.5)
        rows.append((float(t[i]), float(enu[i, 0]), float(enu[i, 1]),
                     float(yaw_gps_deg), 3.0, 0.0))
    return rows


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def setup_cjk_font():
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
                name = font_manager.FontProperties(fname=fp).get_name()
                import matplotlib
                matplotlib.rcParams["font.family"] = name
                matplotlib.rcParams["axes.unicode_minus"] = False
                return name
            except Exception:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="建图结果目录（含 pcd + lidar_poses.txt）")
    ap.add_argument("--pcd", default=None, help="手动指定点云（默认自动找）")
    ap.add_argument("--poses", default=None, help="手动指定轨迹（默认自动找）")
    ap.add_argument("--gps", default=None, help="0x601 candump 日志 或 已解码 CSV")
    ap.add_argument("--imu", default=None, help="FAST-LIVO2 Log/imu.txt（t gx gy gz ax ay az）")
    ap.add_argument("--out", default=None, help="输出 PNG（默认 <dir>/panel.png）")
    ap.add_argument("--voxel", type=float, default=0.15, help="地图显示体素（默认 0.15m）")
    ap.add_argument("--selftest", action="store_true",
                    help="用轨迹合成 GPS 验证对齐链（不需要真 GPS）")
    a = ap.parse_args()

    pcd = a.pcd or locate_inputs(a.dir)[0]
    poses_p = a.poses or locate_inputs(a.dir)[1]
    if not pcd or not os.path.exists(pcd):
        print("!! 找不到点云，检查 --dir/--pcd"); return 1
    if not poses_p or not os.path.exists(poses_p):
        print("!! 找不到轨迹 lidar_poses.txt，检查 --dir/--poses"); return 1

    print("点云:", pcd)
    pts = read_pcd_xyz(pcd)
    pts = pts[np.isfinite(pts).all(axis=1)]
    print("  点数 %d  范围 X[%.1f,%.1f] Y[%.1f,%.1f] Z[%.1f,%.1f]" % (
        len(pts), pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
        pts[:, 2].min(), pts[:, 2].max()))

    print("轨迹:", poses_p)
    P = np.loadtxt(poses_p)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    t_pose = P[:, 0]
    xy_pose = P[:, 1:3]
    z_pose = P[:, 3]
    yaw_pose = np.array([quat_to_yaw(q) for q in P[:, 4:8]])
    step = np.linalg.norm(np.diff(xy_pose, axis=0), axis=1) if len(P) > 1 else np.array([0.0])
    path_len = float(step.sum())
    loop_err = float(np.linalg.norm(xy_pose[-1] - xy_pose[0]))
    print("  帧数 %d  时长 %.1fs  路程 %.1fm  回环误差 %.3fm" % (
        len(P), t_pose[-1] - t_pose[0], path_len, loop_err))

    # ---- GPS ----
    gps_rows = []
    gps_mode = "无"
    if a.selftest:
        gps_rows = make_synthetic_gps(P)
        gps_mode = "合成(自检)"
        print("GPS: 合成 %d 帧（验证对齐链）" % len(gps_rows))
    elif a.gps:
        gps_rows = G.parse_can601(a.gps)
        gps_mode = "文件 %s" % os.path.basename(a.gps)
        print("GPS: 解析 %d 帧 0x601" % len(gps_rows))

    fit = None
    gps_map_xy = None
    if gps_rows:
        pairs = pair_gps_to_traj(gps_rows, t_pose, xy_pose, yaw_pose)
        print("GPS↔轨迹 有效配对（有运动）%d 对" % len(pairs))
        if len(pairs) >= 3:
            Pen = np.array([p[0] for p in pairs])
            Qmap = np.array([p[1] for p in pairs])
            hd = [(p[2], p[3]) for p in pairs]
            fit = G.fit_enu_to_map(Pen, Qmap, hd=hd)
            if fit is not None:
                # 把全部 GPS 投到 map 系画出来
                allE = np.array([[r[1], r[2]] for r in gps_rows])
                gps_map_xy = G.apply_fit(fit, allE)
                print("  拟合: yaw=%.1f° t=(%.1f,%.1f) rms=%.2fm n=%d"
                      % (fit["yaw_deg"], fit["t"][0], fit["t"][1], fit["rms"], fit["n"]))
                if fit["yaw_n"] >= 5:
                    print("  航向约定: sign=%+d bias=%.1f° 残差=%.1f° (n=%d)"
                          % (int(fit["yaw_sign"]), math.degrees(fit["yaw_bias"]),
                             fit["yaw_rms_deg"], fit["yaw_n"]))
        else:
            print("  配对不足 3 对，无法拟合（GPS 时间戳是否与轨迹同一时钟？）")

    # ---- IMU ----
    imu = None
    if a.imu and os.path.exists(a.imu):
        D = np.loadtxt(a.imu)
        if D.ndim == 1:
            D = D.reshape(1, -1)
        if D.shape[1] >= 7:
            imu = {"t": D[:, 0], "ax": D[:, 4], "ay": D[:, 5], "az": D[:, 6],
                   "gx": D[:, 1], "gy": D[:, 2], "gz": D[:, 3]}
            print("IMU: %d 帧（%s）" % (len(D), os.path.basename(a.imu)))

    # ================= 画图 =================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_cjk_font()

    disp = voxel_ds(pts, a.voxel)
    print("显示降采样: %d -> %d 点（体素 %.2fm）" % (len(pts), len(disp), a.voxel))

    fig = plt.figure(figsize=(18, 12), dpi=105)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.22, wspace=0.22)

    # ① 俯视图
    ax = fig.add_subplot(gs[0, 0:2])
    sc = ax.scatter(disp[:, 0], disp[:, 1], c=disp[:, 2], s=0.3, cmap="viridis",
                    linewidths=0, alpha=0.7, rasterized=True)
    ax.plot(xy_pose[:, 0], xy_pose[:, 1], "-", color="tab:blue", lw=2.0, label="建图轨迹 (LIO)")
    ax.scatter(xy_pose[0, 0], xy_pose[0, 1], s=90, marker="o", c="lime",
               edgecolors="k", zorder=6, label="起点")
    ax.scatter(xy_pose[-1, 0], xy_pose[-1, 1], s=90, marker="s", c="red",
               edgecolors="k", zorder=6, label="终点")
    if gps_map_xy is not None:
        ax.plot(gps_map_xy[:, 0], gps_map_xy[:, 1], "--", color="limegreen",
                lw=1.6, alpha=0.9, label="GPS 投到 map（真值）")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("map X (m)"); ax.set_ylabel("map Y (m)")
    ax.set_title("① 俯视图：地图点云(按z上色) + 建图轨迹 + GPS真值")
    ax.legend(loc="upper right", fontsize=9, markerscale=1.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("z (m)")

    # ② 侧视图 X-Z
    ax2 = fig.add_subplot(gs[0, 2])
    sub = disp[::max(1, len(disp) // 60000)]
    ax2.scatter(sub[:, 0], sub[:, 2], s=0.4, c="steelblue", alpha=0.4, linewidths=0)
    ax2.plot(xy_pose[:, 0], z_pose, "-", color="tab:red", lw=1.5, label="轨迹 z")
    ax2.set_xlabel("map X (m)"); ax2.set_ylabel("z (m)")
    ax2.set_title("② 侧视 X-Z：看地形 / z 漂移")
    ax2.grid(alpha=0.25); ax2.legend(fontsize=9)

    # ③ 姿态：LIO 轨迹四元数（可信估计）为主，IMU 加速度反算为辅
    ax3 = fig.add_subplot(gs[1, 0])
    rp_lio = np.array([quat_to_rp(q) for q in P[:, 4:8]])
    tp = t_pose - t_pose[0]
    ax3.plot(tp, rp_lio[:, 0], lw=1.4, color="tab:orange", label="roll (LIO)")
    ax3.plot(tp, rp_lio[:, 1], lw=1.4, color="tab:green", label="pitch (LIO)")
    if imu is not None:
        # 说明：从原始加速度 atan2(ay,az)/atan2(-ax,..) 反算的姿态会被"线性加速度"
        # 污染（急加/减速、过坎时 |acc| 偏离 1g），不是真姿态；只作"运动激励"提示。
        # 单位：本机 imu.txt 的 |acc| 中位≈1.0 → 单位是 g（不是 m/s²）。
        norm = np.sqrt(imu["ax"] ** 2 + imu["ay"] ** 2 + imu["az"] ** 2)
        acc_pitch = np.degrees(np.arctan2(-imu["ax"],
                            np.sqrt(imu["ay"] ** 2 + imu["az"] ** 2) + 1e-9))
        ax3.plot(imu["t"], acc_pitch, lw=0.6, color="0.6", alpha=0.7,
                 label="pitch|加速度反算(含线加速度)")
        ax3.set_title("③ 姿态：LIO 估计(主) vs IMU 加速度反算(含线加速度,仅参考)")
    else:
        ax3.set_title("③ 姿态（来自轨迹四元数）")
    ax3.set_ylabel("deg")
    ax3.set_xlabel("time (s)"); ax3.grid(alpha=0.25); ax3.legend(fontsize=8, loc="upper right")

    # ④ GPS 对齐
    ax4 = fig.add_subplot(gs[1, 1])
    if fit is not None:
        Pen = np.array([p[0] for p in pairs])
        Qmap = np.array([p[1] for p in pairs])
        Pm = G.apply_fit(fit, Pen)
        ax4.scatter(Qmap[:, 0], Qmap[:, 1], s=14, c="tab:blue", label="LIO 轨迹点")
        ax4.scatter(Pm[:, 0], Pm[:, 1], s=10, c="limegreen", marker="x", label="GPS→map")
        res = np.linalg.norm(Qmap - Pm, axis=1)
        ax4.set_title("④ GPS↔LIO 对齐（残差 中位 %.2fm / 95%% %.2fm）"
                      % (np.median(res), np.percentile(res, 95)))
        ax4.text(0.02, 0.98, "yaw=%.1f°\nrms=%.2fm\nn=%d\n航向残差=%.1f°"
                 % (fit["yaw_deg"], fit["rms"], fit["n"], fit["yaw_rms_deg"]),
                 transform=ax4.transAxes, va="top", fontsize=9,
                 bbox=dict(boxstyle="round", fc="w", alpha=0.8))
        ax4.legend(fontsize=8, loc="lower right")
    else:
        ax4.text(0.5, 0.5, "无 GPS 数据\n（--gps 给 candump 或 --selftest）",
                 ha="center", va="center", transform=ax4.transAxes, fontsize=11)
        ax4.set_xticks([]); ax4.set_yticks([])
    ax4.set_aspect("equal"); ax4.grid(alpha=0.25)

    # ⑤ 摘要文字
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    lines = [
        "===== 建图结果摘要 =====",
        "点云点数 : %d" % len(pts),
        "地图范围 : X[%.0f,%.0f] Y[%.0f,%.0f]" % (
            pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()),
        "z 范围   : [%.1f, %.1f] m" % (pts[:, 2].min(), pts[:, 2].max()),
        "轨迹帧数 : %d" % len(P),
        "时长     : %.1f s" % (t_pose[-1] - t_pose[0]),
        "路程     : %.1f m" % path_len,
        "离起点最远: %.1f m" % float(np.linalg.norm(xy_pose - xy_pose[0], axis=1).max()),
        "回环误差 : %.2f m (%.2f%%)" % (loop_err, 100 * loop_err / max(path_len, 1e-6)),
        "",
        "GPS      : %s" % gps_mode,
        "",
        "z 末-首  : %+.2f m (z 自洽判据 ≤0.3)" % (z_pose[-1] - z_pose[0]),
        "姿态(LIO) : roll中位%.1f° pitch中位%.1f° Δpitch %.1f°" % (
            np.median(rp_lio[:, 0]), np.median(rp_lio[:, 1]),
            rp_lio[:, 1].max() - rp_lio[:, 1].min()),
    ]
    if fit is not None:
        lines += [
            "GPS 拟合rms: %.2f m" % fit["rms"],
            "map↔ENU yaw: %.1f°" % fit["yaw_deg"],
            "GPS 航向残差: %.1f°" % fit["yaw_rms_deg"],
        ]
        verdict = ("✓ 地图与 GPS 一致，可作定位先验" if fit["rms"] < 3.0
                   else "⚠ GPS 残差偏大，核对 GPS 时间/坐标系")
        lines += ["", verdict]
    else:
        lines += ["", "（无 GPS 真值，仅 LIO 自洽性）"]
    ax5.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10,
             transform=ax5.transAxes)

    fig.suptitle("建图结果质检：%s" % os.path.basename(os.path.normpath(a.dir)),
                 fontsize=15, y=0.98)

    out = a.out or os.path.join(a.dir, "panel.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("\n已保存:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
