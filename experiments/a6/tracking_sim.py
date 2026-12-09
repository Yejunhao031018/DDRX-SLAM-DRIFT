#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A6-c：在线跟踪仿真 —— 验证新门控阈值(0.55/0.45)不会误伤正常跟踪。

## 为什么必须做

a6 时间留出只测了「真值位姿下的 inlier」和「无配准的纯平移扰动」。
后者是worst-case（点被硬平移、不给算法收敛机会），不代表真实跟踪：
真实跟踪每帧都有 ±1m 搜索窗，能把 LIO 漂移拉回来，收敛后 inlier 应接近 1。

## 本实验（部署真实路径）

单帧 pcd 已在 map 系（已验证）。所以：
  src = 奇数帧点云（map 系，未参与建图）
  T0  = 在真值(单位阵)上叠加「LIO 漂移」扰动
  -> 跑 map_localizer.correlative_multiscale_align（部署同一函数、同参数）
  -> 记录收敛位姿误差 + 收敛后 inlier/rms

漂移档：平移 {0.15,0.3,0.6,1.0} m × yaw {1,3,5}°（2Hz 修正间隔的合理范围）
判据：坏跟踪(0.29 外场) 与 好跟踪(收敛后 inlier) 是否被 0.55/0.45 干净分开。

输出 experiments/a6/tracking_sim.json
"""
from __future__ import print_function
import os, sys, glob, json, math
import numpy as np

WS = "/home/yjh/fast_livo2_ws"
sys.path.insert(0, os.path.join(WS, "src/lidar_localization/scripts"))
sys.path.insert(0, os.path.join(WS, "experiments/a6"))
import map_localizer as M
from out_of_map_calib import read_pcd_xyz
from scipy.spatial import cKDTree

MAPDIR = os.path.join(WS, "map/map_1119_yjh_v4")
OUT = os.path.join(WS, "experiments/a6")
VOX = 0.25


def main():
    files = sorted(glob.glob(os.path.join(MAPDIR, "1795100*.pcd")))
    files = [f for f in files if os.path.getsize(f) > 1000]
    build_files = files[::2]
    test_files = files[1::2]
    print("建图帧 %d  评测帧 %d" % (len(build_files), len(test_files)))

    # 建图：偶数帧
    raw = np.concatenate([read_pcd_xyz(f) for f in build_files], axis=0)
    mp = M.voxel_downsample(raw, VOX)
    mn, _ = M.estimate_features(mp, k=10)
    keep = np.abs(mn[:, 2]) < 0.7
    mp_f, mn_f = mp[keep], mn[keep]
    tree = cKDTree(mp_f)
    print("地图 %d -> %d (地面过滤)" % (len(mp), len(mp_f)))

    rng = np.random.default_rng(20261210)
    N = 60
    step = max(1, len(test_files) // N)
    sample = test_files[::step][:N]

    # 漂移档：(平移m, yaw度)
    drifts = [(0.15, 1.0), (0.30, 2.0), (0.60, 3.0), (1.00, 5.0)]

    rows = []
    for fi, fp in enumerate(sample):
        try:
            pts = read_pcd_xyz(fp)
        except Exception:
            continue
        if len(pts) < 100:
            continue
        ds = M.voxel_downsample(pts, VOX)
        sn, _ = M.estimate_features(ds, k=min(10, len(ds) - 1)) if len(ds) > 10 else (np.zeros((len(ds), 3)), 0)
        fg = ds[np.abs(sn[:, 2]) < 0.7] if len(ds) > 10 else ds
        if len(fg) < 50:
            fg = ds
        if len(fg) < 30:
            continue

        rec = {"file": os.path.basename(fp), "n_fg": len(fg)}
        for (tm, ym) in drifts:
            ang = rng.uniform(0, 2 * np.pi)
            dyaw = ym * rng.choice([-1, 1])
            off = np.array([tm * np.cos(ang), tm * np.sin(ang), 0.0])
            # T0 = 真值(单位阵) 先转 dyaw 再平移 off（世界系平移）
            R0 = M.rot_z(dyaw)
            T0 = M.T_from_rt(R0, off)
            try:
                # 部署参数：corr(1.0,0.5) corr_yaw(5.0,1.25) fine(0.4,30) 3dof
                T_new, inlier, rms, _sc, _sc0 = M.correlative_multiscale_align(
                    fg, mp_f, mn_f, tree, T0,
                    corr=(1.0, 0.5), corr_yaw=(5.0, 1.25),
                    fine=(0.4, 30), constrain_3dof=True,
                    prefer_init=False, init_margin=0.15)
            except Exception as e:
                rec["err_%.2f_%.1f" % (tm, ym)] = str(e)
                continue
            dT = T_new  # 真值是单位阵，误差就是 T_new 自身
            e_t = float(np.linalg.norm(dT[:3, 3]))
            e_y = float(abs(math.degrees(math.atan2(dT[1, 0], dT[0, 0]))))
            rec["inl_%.2f_%.1f" % (tm, ym)] = float(inlier)
            rec["rms_%.2f_%.1f" % (tm, ym)] = float(rms)
            rec["et_%.2f_%.1f" % (tm, ym)] = e_t
            rec["ey_%.2f_%.1f" % (tm, ym)] = e_y
        rows.append(rec)
        if (fi + 1) % 15 == 0:
            k = "inl_%.2f_%.1f" % drifts[-1]
            print("  %d/%d  最后档 inl=%.3f err_t=%.3f" % (
                fi + 1, len(sample), rec.get(k, -1), rec.get("et_%.2f_%.1f" % drifts[-1], -1)))

    if not rows:
        print("无样本"); return

    print("\n=== 在线跟踪仿真：收敛后统计（真值=单位阵）===")
    print("  %-14s %-22s %-16s %s" % ("漂移(m,deg)", "inlier min/p5/p50", "rms p50/p95", "err_t p50/p95"))
    summary = {}
    for (tm, ym) in drifts:
        ik = "inl_%.2f_%.1f" % (tm, ym)
        rk = "rms_%.2f_%.1f" % (tm, ym)
        ek = "et_%.2f_%.1f" % (tm, ym)
        ii = np.array([r[ik] for r in rows if ik in r])
        rr = np.array([r[rk] for r in rows if rk in r])
        ee = np.array([r[ek] for r in rows if ek in r])
        if not len(ii):
            continue
        print("  %-14s %5.3f/%5.3f/%5.3f    %5.3f/%5.3f   %5.3f/%5.3f" % (
            "%.2f,%.0f" % (tm, ym), ii.min(), np.percentile(ii, 5), np.percentile(ii, 50),
            np.percentile(rr, 50), np.percentile(rr, 95), np.percentile(ee, 50), np.percentile(ee, 95)))
        summary["%.2f_%.1f" % (tm, ym)] = {
            "inl_min": float(ii.min()), "inl_p5": float(np.percentile(ii, 5)),
            "inl_p50": float(np.percentile(ii, 50)),
            "rms_p50": float(np.percentile(rr, 50)),
            "err_t_p50": float(np.percentile(ee, 50)), "err_t_p95": float(np.percentile(ee, 95)),
            "n": int(len(ii)),
        }

    # 门控命中率：在 0.55 / 0.45 阈值下，好跟踪被判 TRACKING / LOST 的比例
    print("\n=== 门控误伤率（好跟踪被判 LOST 的比例）===")
    all_inl = []
    for (tm, ym) in drifts:
        ik = "inl_%.2f_%.1f" % (tm, ym)
        v = [r[ik] for r in rows if ik in r]
        all_inl += v
    all_inl = np.array(all_inl)
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
        print("  阈值 %.2f：好跟踪 inlier<阈值 的比例 = %.1f%%（=被误判 LOST）" % (
            thr, 100 * (all_inl < thr).mean()))

    summary["drifts"] = ["%.2f_%.1f" % d for d in drifts]
    summary["gate_miss"] = {("%.2f" % t): float((all_inl < t).mean()) for t in (0.40, 0.45, 0.50, 0.55, 0.60)}
    summary["rows"] = rows
    with open(os.path.join(OUT, "tracking_sim.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n写出 %s" % os.path.join(OUT, "tracking_sim.json"))


if __name__ == "__main__":
    main()
