#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用「图内真值帧」标定 OUT_OF_MAP 门控阈值。

数据来源：
  map/map_1119_yjh_v4/*.pcd        2429 帧建图时的单帧点云（图内）
  map/map_1119_yjh_v4/lidar_poses.txt  每帧对应的位姿（t x y z, q x y z w）

做法：
  1. 抽样 N 帧图内点云，用真值位姿把它们搬到 map 系
  2. 用同一套地图（voxel 0.25 + 地面过滤）
  3. 直算「真值位姿下的 inlier」，得到正样本分辨率的分布
  4. 与场地外实测（0.25~0.29）对比，给出可分阈值

输出：experiments/a6/out_of_map_calib.json
"""
from __future__ import print_function
import os, sys, glob, json, math
import numpy as np

WS = "/home/yjh/fast_livo2_ws"
sys.path.insert(0, os.path.join(WS, "src/lidar_localization/scripts"))
import map_localizer as M
import test_reloc_node_config as T

MAP = os.path.join(WS, "map/map_1119_yjh_v4/all_downsampled_points.pcd")
POSE = os.path.join(WS, "map/map_1119_yjh_v4/lidar_poses.txt")
OUT = os.path.join(WS, "experiments/a6")


def read_pcd_xyz(path):
    """读 PCD（binary / ascii），返回 Nx3 float64。"""
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if not line:
                continue
            if line.startswith("DATA"):
                kind = line.split()[1]
                break
            p = line.split()
            if len(p) >= 2:
                hdr[p[0]] = " ".join(p[1:])
        n = int(hdr["POINTS"])
        fields = hdr["FIELDS"].split()
        sizes = [int(x) for x in hdr["SIZE"].split()]
        types = hdr["TYPE"].split()
        counts = [int(x) for x in hdr.get("COUNT", " ".join(["1"] * len(fields))).split()]
        if kind == "binary":
            dt = []
            for fn, sz, ty, ct in zip(fields, sizes, types, counts):
                base = {"F": "f", "U": "u", "I": "i"}[ty]
                dt.append((fn, "%s%d" % (base, sz), (ct,)) if ct > 1 else (fn, "%s%d" % (base, sz)))
            raw = np.frombuffer(f.read(n * sum(sizes)), dtype=np.dtype(dt))
            return np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
        # ascii
        arr = np.loadtxt(f, max_rows=n)
        ix = [fields.index(k) for k in ("x", "y", "z")]
        return arr[:, ix].astype(np.float64)


def load_poses(path):
    poses = []
    with open(path) as f:
        for ln in f:
            t = ln.split()
            if len(t) < 8:
                continue
            ts = float(t[0])
            tx, ty, tz = float(t[1]), float(t[2]), float(t[3])
            qx, qy, qz, qw = float(t[4]), float(t[5]), float(t[6]), float(t[7])
            poses.append((ts, (tx, ty, tz, qx, qy, qz, qw)))
    return poses


def quat_xyzw_to_R(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)

    print("=== 加载地图 ===")
    map_pts, map_normals, tree = T.node_load_map(MAP)

    print("=== 读位姿 ===")
    poses = load_poses(POSE)
    print("  %d 条位姿" % len(poses))

    files = sorted(glob.glob(os.path.join(WS, "map/map_1119_yjh_v4/1795100*.pcd")))
    print("  %d 个单帧 pcd" % len(files))

    # 用时间戳把 pcd 和位姿对上
    ts2pose = {}
    for ts, p in poses:
        ts2pose[round(ts, 3)] = p

    N_SAMPLE = 200
    step = max(1, len(files) // N_SAMPLE)
    sample = files[::step][:N_SAMPLE]

    gates = (0.3, 0.4, 0.5, 0.6)
    rows = []
    fail = 0
    for i, fp in enumerate(sample):
        base = os.path.basename(fp).replace(".pcd", "")
        try:
            ts = round(float(base), 3)
        except ValueError:
            continue
        pose = ts2pose.get(ts)
        if pose is None:
            fail += 1
            continue
        try:
            pts = read_pcd_xyz(fp)
        except Exception:
            fail += 1
            continue
        if len(pts) < 100:
            fail += 1
            continue

        tx, ty, tz, qx, qy, qz, qw = pose
        Ttrue = M.T_from_rt(quat_xyzw_to_R(qx, qy, qz, qw), np.array([tx, ty, tz]))
        # 一致性校验：单帧点云已是 map 系，其成像中心应贴近传感器位姿
        center_dist = float(np.hypot(pts[:, 0].mean() - tx, pts[:, 1].mean() - ty))

        # 采集/建图用的单帧 pcd 已在 map 系（已验证：质心距位姿平移 5.9m，符合 360° 扫描）
        # 所以不需要再乘 Ttrue；位姿仅用于一致性校验
        ds = M.voxel_downsample(pts, 0.25) if hasattr(M, "voxel_downsample") else pts
        pts_map = ds

        sn, _ = M.estimate_features(pts_map, k=min(10, len(pts_map) - 1))
        fg = pts_map[np.abs(sn[:, 2]) < 0.7]
        if len(fg) < 50:
            fg = pts_map

        d, _ = M._kdtree_query(tree, fg, workers=-1)
        rec = {"idx": i, "file": os.path.basename(fp), "npts": len(pts),
               "n_ds": len(ds), "n_fg": len(fg),
               "center_dist": center_dist,
               "rms_true": float(np.sqrt((d[d < 0.5] ** 2).mean())) if (d < 0.5).any() else None}
        for g in gates:
            rec["inl_%.1f" % g] = float((d < g).mean())
        rows.append(rec)

        if (i + 1) % 25 == 0:
            print("  %d/%d  最近 inl@0.4=%.3f" % (i + 1, len(sample), rec["inl_0.4"]))

    print("\n=== 正样本（图内真值位姿）统计 ===")
    if not rows:
        print("  没有有效样本")
        return
    for g in gates:
        key = "inl_%.1f" % g
        v = np.array([r[key] for r in rows])
        print("  gate %.1fm: n=%d  min=%.3f p1=%.3f p5=%.3f p50=%.3f" % (
            g, len(v), v.min(), np.percentile(v, 1), np.percentile(v, 5), np.percentile(v, 50)))

    NEG = {"场地外实测（field_capture 697 帧最佳）": 0.29,
           "场地外单帧精配": 0.26}
    print("\n=== 与负样本对比 ===")
    for k, v in NEG.items():
        print("  %-32s inl@0.4 = %.2f" % (k, v))

    v04 = np.array([r["inl_0.4"] for r in rows])
    print("\n=== 阈值建议（gate=0.4）===")
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        pass_rate = float((v04 >= thr).mean())
        print("  OUT_OF_MAP 判据 inl<%.2f  →  正样本误判 %.1f%%" % (thr, 100 * (1 - pass_rate)))

    summary = {
        "n_files": len(files), "n_sampled": len(sample), "n_valid": len(rows),
        "n_fail": fail,
        "gates": list(gates),
        "stats": {("inl_%.1f" % g): {
            "min": float(np.min([r["inl_%.1f" % g] for r in rows])),
            "p1": float(np.percentile([r["inl_%.1f" % g] for r in rows], 1)),
            "p5": float(np.percentile([r["inl_%.1f" % g] for r in rows], 5)),
            "p50": float(np.percentile([r["inl_%.1f" % g] for r in rows], 50)),
        } for g in gates},
        "negative": NEG,
        "rows": rows,
    }
    with open(os.path.join(OUT, "out_of_map_calib.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n写出 %s" % os.path.join(OUT, "out_of_map_calib.json"))


if __name__ == "__main__":
    main()
