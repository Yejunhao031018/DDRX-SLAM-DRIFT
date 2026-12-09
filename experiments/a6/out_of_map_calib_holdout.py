#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A6-b：用【时间留出】消除自证偏差，重新标定 rms / inlier 门控。

## 为什么必须重做

out_of_map_calib.py 用的 200 帧正样本，**正是建图所用同一批帧**，
`all_downsampled_points.pcd` 就是它们拼起来的。所以那批帧的
    inlier≈0.99  rms≈0.11
只是「点本来就在图里」的体素下限，**不代表真车实跑的配准精度**。
a2_roc 亦同理（loc_robust.bag 与 loc_robust_1123_222906 同会话）。

## 本实验的无偏做法

map/map_1119_yjh_v4 有 2429 帧按时间排序的单帧点云（已确认都在 map 系）。
用【偶数帧】建图，用【奇数帧】评测。奇数帧是 0.1s 后的独立观测，
**从未参与建图**，其 rms 反映真实的跨观测配准残差。

对照：
  1. 留出正样本：奇数帧在【真值位姿】下的 inlier / rms
  2. 位姿扰动敏感性：把真值位姿平移 ±0.25/0.5/1.0 m，看 rms 如何增大
     （直接回答「rms 能否区分对/错」——扰动后就是「错解」）
  3. 场外负样本已知 0.26~0.29（field_capture）

输出 experiments/a6/out_of_map_calib_holdout.json
"""
from __future__ import print_function
import os, sys, glob, json, math
import numpy as np

WS = "/home/yjh/fast_livo2_ws"
sys.path.insert(0, os.path.join(WS, "src/lidar_localization/scripts"))
sys.path.insert(0, os.path.join(WS, "experiments/a6"))
import map_localizer as M
from out_of_map_calib import read_pcd_xyz, load_poses

MAPDIR = os.path.join(WS, "map/map_1119_yjh_v4")
POSE = os.path.join(MAPDIR, "lidar_poses.txt")
OUT = os.path.join(WS, "experiments/a6")

VOX = 0.25
GATE = 0.4
RMS_GATE = 0.5      # 与 point_to_plane 的 max_dist 一致，用于 rms 统计


def to_map_array(files):
    pts_all = []
    for fp in files:
        try:
            p = read_pcd_xyz(fp)
        except Exception:
            continue
        if len(p) < 100:
            continue
        pts_all.append(p)
    return np.concatenate(pts_all, axis=0)


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)

    files = sorted(glob.glob(os.path.join(MAPDIR, "1795100*.pcd")))
    files = [f for f in files if os.path.getsize(f) > 1000]
    print("单帧 pcd: %d" % len(files))

    # 时间留出：偶数建图，奇数评测
    build_files = files[::2]
    test_files = files[1::2]
    print("建图帧 %d  评测帧 %d" % (len(build_files), len(test_files)))

    # ---------- 建图（只含偶数帧）----------
    print("\n=== 由偶数帧建图 ===")
    raw = to_map_array(build_files)
    print("  原始点数 %d" % len(raw))
    mp = M.voxel_downsample(raw, VOX)
    print("  voxel %.2f -> %d" % (VOX, len(mp)))
    mn, _ = M.estimate_features(mp, k=10)
    keep = np.abs(mn[:, 2]) < 0.7
    mp_f, mn_f = mp[keep], mn[keep]
    print("  地面过滤 -> %d" % len(mp_f))
    from scipy.spatial import cKDTree
    tree = cKDTree(mp_f)
    print("  KDTree 建好")

    # ---------- 评测（奇数帧，真值位姿 + 扰动）----------
    print("\n=== 评测奇数帧（独立观测）===")
    rng = np.random.default_rng(20261209)
    N_SAMPLE = 150
    step = max(1, len(test_files) // N_SAMPLE)
    sample = test_files[::step][:N_SAMPLE]

    perturb_mags = [0.0, 0.25, 0.5, 1.0]
    rows = []
    for i, fp in enumerate(sample):
        try:
            pts = read_pcd_xyz(fp)
        except Exception:
            continue
        if len(pts) < 100:
            continue
        ds = M.voxel_downsample(pts, VOX)
        sn, _ = M.estimate_features(ds, k=min(10, len(ds) - 1)) if len(ds) > 10 else (np.zeros((len(ds), 3)), None)
        fg = ds[np.abs(sn[:, 2]) < 0.7] if len(ds) > 10 else ds
        if len(fg) < 50:
            fg = ds

        rec = {"file": os.path.basename(fp), "n_ds": len(ds), "n_fg": len(fg)}
        for mag in perturb_mags:
            # 随机方向水平平移 mag
            if mag == 0.0:
                P = fg
            else:
                ang = rng.uniform(0, 2 * np.pi)
                off = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0])
                P = fg + off
            d, _ = M._kdtree_query(tree, P, workers=-1)
            rec["inl_%.2f" % mag] = float((d < GATE).mean())
            dm = d[d < RMS_GATE]
            rec["rms_%.2f" % mag] = float(np.sqrt((dm ** 2).mean())) if dm.size else None
            # 也给一个「同点对自身残差」参考：留出帧的点到留出地图的最近距离中位
            rec["d50_%.2f" % mag] = float(np.percentile(d, 50))
        rows.append(rec)
        if (i + 1) % 25 == 0:
            r = rec
            print("  %d/%d  mag0 inl=%.3f rms=%.3f | mag1.0 inl=%.3f" % (
                i + 1, len(sample), r["inl_0.00"], r["rms_0.00"] or -1, r["inl_1.00"]))

    if not rows:
        print("无有效样本"); return

    print("\n=== 真值位姿（留出帧）统计 ===")
    v = np.array([r["inl_0.00"] for r in rows])
    rv = np.array([r["rms_0.00"] for r in rows if r["rms_0.00"] is not None])
    print("  inlier@%.1f: min=%.3f p1=%.3f p5=%.3f p50=%.3f" % (
        GATE, v.min(), np.percentile(v, 1), np.percentile(v, 5), np.percentile(v, 50)))
    print("  rms      : min=%.3f p5=%.3f p50=%.3f p95=%.3f max=%.3f" % (
        rv.min(), np.percentile(rv, 5), np.percentile(rv, 50), np.percentile(rv, 95), rv.max()))

    print("\n=== 扰动敏感性（rms 随错位增大）===")
    print("  %-8s %-16s %-16s %s" % ("扰动(m)", "rms p5/p50/p95", "inlier p5/p50", "n"))
    for mag in perturb_mags:
        rr = np.array([r["rms_%.2f" % mag] for r in rows if r["rms_%.2f" % mag] is not None])
        ii = np.array([r["inl_%.2f" % mag] for r in rows])
        print("  %-8.2f %5.3f/%5.3f/%5.3f    %5.3f/%5.3f       %d" % (
            mag, np.percentile(rr, 5), np.percentile(rr, 50), np.percentile(rr, 95),
            np.percentile(ii, 5), np.percentile(ii, 50), len(rr)))

    summary = {
        "n_build": len(build_files), "n_test": len(test_files), "n_valid": len(rows),
        "voxel": VOX, "gate": GATE,
        "rms_true": {"p5": float(np.percentile(rv, 5)), "p50": float(np.percentile(rv, 50)),
                     "p95": float(np.percentile(rv, 95)), "max": float(rv.max())},
        "inlier_true": {"min": float(v.min()), "p5": float(np.percentile(v, 5)),
                        "p50": float(np.percentile(v, 50))},
        "perturb": {("%.2f" % m): {
            "rms_p50": float(np.percentile([r["rms_%.2f" % m] for r in rows if r["rms_%.2f" % m] is not None], 50)),
            "inl_p50": float(np.percentile([r["inl_%.2f" % m] for r in rows], 50)),
        } for m in perturb_mags},
        "rows": rows,
    }
    with open(os.path.join(OUT, "out_of_map_calib_holdout.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n写出 %s" % os.path.join(OUT, "out_of_map_calib_holdout.json"))


if __name__ == "__main__":
    main()
