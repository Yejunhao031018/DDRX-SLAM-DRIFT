#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FAST-LIVO2（MID-360 纯 LIO）一次建图运行的质量分析。

用法（一般放在建图退出、PCD 已保存之后跑）:
    python3 scripts/analyze_run.py                          # 用 Log/pcd 下的默认输出 + 最新日志
    python3 scripts/analyze_run.py --log ~/run2.log          # 指定建图日志（统计残差/退化帧）
    python3 scripts/analyze_run.py --pcd x.pcd --poses x.txt

输出:
    1) 点云：点数、体素去重率（判断是否原地重复堆点）、空间范围、高度分布
    2) 轨迹：时长、路程、离起点最远距离、回环误差、转角、运动帧占比、速度
    3) 日志：LIO 残差均值/最大、低特征帧数、ERROR/警告行
    4) 结论：这次是"走场"还是"原地"，精度是否正常
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

FIELDS_DTYPE = {
    "F": {4: "f4", 8: "f8"},
    "I": {1: "i1", 2: "i2", 4: "i4", 8: "i8"},
    "U": {1: "u1", 2: "u2", 4: "u4", 8: "u8"},
}


def read_pcd_header_and_xyz(path):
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
                data_type = value.strip().lower()
                break
        if data_type != "binary":
            raise RuntimeError("仅支持 DATA binary（当前 %s）" % data_type)
        fields = header["FIELDS"].split()
        sizes = [int(s) for s in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(c) for c in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        n = int(header["POINTS"])
        dtype = np.dtype([(nm, FIELDS_DTYPE[t][s], (c,) if c > 1 else ())
                          for nm, t, s, c in zip(fields, types, sizes, counts)])
        raw = np.frombuffer(f.read(dtype.itemsize * n), dtype=dtype, count=n)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    return header, xyz


def quat_to_yaw(q):
    """四元数 (x,y,z,w) -> 偏航角（弧度）。"""
    x, y, z, w = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def analyze_cloud(path):
    print("\n== 1) 点云 ==")
    if not os.path.exists(path):
        print("!! 找不到点云文件: %s" % path)
        return None
    header, pts = read_pcd_header_and_xyz(path)
    pts = pts[np.isfinite(pts).all(axis=1)]
    size_mb = os.path.getsize(path) / 1e6
    print("文件: %s (%.1f MB)" % (path, size_mb))
    print("点数: %s" % format(len(pts), ","))
    if not len(pts):
        return {"empty": True}

    vox = {}
    for vs in (0.05, 0.10, 0.20):
        keys = np.floor(pts / vs).astype(np.int64)
        vox[vs] = len(np.unique(keys, axis=0))
        print("  体素 %.2f m -> 唯一体素 %10s (重复率 %.0f×)" % (
            vs, format(vox[vs], ","), len(pts) / max(vox[vs], 1)))

    print("  范围 X[%.2f, %.2f] Y[%.2f, %.2f] Z[%.2f, %.2f]" % (
        pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
        pts[:, 2].min(), pts[:, 2].max()))
    r = np.linalg.norm(pts[:, :2], axis=1)
    for th in (1, 3, 5, 10, 20):
        print("  水平距原点 <%2d m: %6.2f%%" % (th, 100.0 * (r < th).mean()))

    z = pts[:, 2]
    zlo, zhi = np.percentile(z, [1, 99])
    print("  z 分位 P1/P50/P99: %.2f / %.2f / %.2f m" % (
        zlo, np.median(z), zhi))
    return {"n": len(pts), "vox": vox, "xyz": pts}


def analyze_traj(path):
    print("\n== 2) 轨迹 ==")
    if not os.path.exists(path):
        print("!! 找不到轨迹文件: %s" % path)
        return None
    # 每行: timestamp x y z qx qy qz qw
    P = np.loadtxt(path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    t, pos, q = P[:, 0], P[:, 1:4], P[:, 4:8]
    dur = t[-1] - t[0]
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1) if len(pos) > 1 else np.array([0.0])
    yaw = np.unwrap(np.array([quat_to_yaw(qq) for qq in q]))
    dist_from_start = np.linalg.norm(pos - pos[0], axis=1)
    speed = step * 10.0  # poses 按 10 Hz 记录

    print("时长: %.1f s   位姿帧数: %s" % (dur, format(len(pos), ",")))
    print("路径长度: %.2f m   离起点最远: %.2f m" % (step.sum(), dist_from_start.max()))
    print("回环误差(末帧相对首帧): %.3f m" % dist_from_start[-1])
    print("航向总转角: %.1f deg" % np.degrees(yaw.ptp()))
    print("速度 m/s: 均值 %.3f  最大 %.3f  运动帧占比(>0.05 m/s): %.1f%%" % (
        speed.mean(), speed.max(), 100.0 * (speed > 0.05).mean()))
    print("包围盒: X[%.2f, %.2f] Y[%.2f, %.2f] Z[%.2f, %.2f]" % (
        pos[:, 0].min(), pos[:, 0].max(), pos[:, 1].min(), pos[:, 1].max(),
        pos[:, 2].min(), pos[:, 2].max()))
    return {"dur": dur, "path": step.sum(), "far": dist_from_start.max(),
            "loop_err": dist_from_start[-1], "yaw": np.degrees(yaw.ptp()),
            "moving_pct": 100.0 * (speed > 0.05).mean(), "speed_max": speed.max(),
            "n": len(pos)}


def analyze_log(path):
    print("\n== 3) 建图日志 ==")
    if not path or not os.path.exists(path):
        print("(未提供日志，跳过；可用 --log 指定)")
        return None
    txt = open(path, "r", errors="replace").read()
    frames = len(re.findall(r"Get LiDAR, its header time", txt))
    res = [float(x) for x in re.findall(r"average residual:\s*([0-9.eE+-]+)", txt)]
    feats = []
    for m in re.finditer(r"effective feature num:\s*(\d+)", txt):
        feats.append(int(m.group(1)))
    errs = len(re.findall(r"\[ERROR\]", txt))
    print("处理帧数(日志): %s   残差样本: %s" % (format(frames, ","), format(len(res), ",")))
    if res:
        print("残差: 均值 %.4f  最大 %.4f   >0.1 的帧: %d" % (
            np.mean(res), np.max(res), sum(1 for v in res if v > 0.1)))
    if feats:
        print("有效特征: 均值 %.0f  最小 %d   <50 的帧: %d" % (
            np.mean(feats), min(feats), sum(1 for v in feats if v < 50)))
    print("ERROR 行数: %d" % errs)
    return {"frames": frames, "res_mean": np.mean(res) if res else None,
            "res_max": np.max(res) if res else None,
            "low_feat": sum(1 for v in feats if v < 50), "errors": errs}


def main():
    ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pcd_dir = os.path.join(ws, "src/FAST-LIVO2/Log/pcd")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None,
                    help="一次运行的输出目录（如 map/lab_room_1），自动推导 pcd/poses/log")
    ap.add_argument("--pcd", default=None)
    ap.add_argument("--poses", default=None)
    ap.add_argument("--log", default=None, help="建图日志（统计残差/退化帧）")
    a = ap.parse_args()

    run_dir = a.dir
    if run_dir is None and os.path.basename(os.path.normpath(pcd_dir)) == "pcd":
        run_dir = None
    ref_dir = run_dir if run_dir else pcd_dir
    if a.pcd is None:
        # 关键帧模式（KF_INTERVAL>0）只写 all_downsampled_points.pcd，这里依次回退
        for cand in ("all_raw_points.pcd", "all_downsampled_points.pcd", "map.ply"):
            pth = os.path.join(ref_dir, cand)
            if os.path.exists(pth):
                a.pcd = pth
                break
        a.pcd = a.pcd or os.path.join(ref_dir, "all_raw_points.pcd")
    a.poses = a.poses or os.path.join(ref_dir, "lidar_poses.txt")
    if a.log is None:
        cand = os.path.join(ref_dir, "run.log")
        a.log = cand if os.path.exists(cand) else None
    if run_dir:
        print("分析目录: %s" % run_dir)

    print("==== FAST-LIVO2 / MID-360 建图结果分析 ====")
    cloud = analyze_cloud(a.pcd)
    traj = analyze_traj(a.poses)
    lg = analyze_log(a.log)

    print("\n== 4) 结论 ==")
    if traj:
        if traj["far"] < 2.0:
            print("· 传感器几乎原地（离起点最远 %.2f m）：地图是原地累积，"
                  "看不出走场效果，建议真正走 5 m 以上再看。" % traj["far"])
        else:
            print("· 走场检测通过：离起点最远 %.2f m，路程 %.2f m。" % (
                traj["far"], traj["path"]))
        if traj["path"] > 3.0:
            ratio = traj["loop_err"] / max(traj["path"], 1e-6)
            print("· 回环误差 %.3f m（相对路程 %.2f%%）%s" % (
                traj["loop_err"], 100 * ratio,
                "—— 漂移可接受" if ratio < 0.03 else "—— 偏大，建议调参"))
    if cloud and cloud.get("vox"):
        raw, uniq = cloud["n"], cloud["vox"][0.05]
        print("· 5 cm 体素去重后 %s 点（原始 %s，重复 %.0f×）%s" % (
            format(uniq, ","), format(raw, ","), raw / max(uniq, 1),
            "；重复率高说明长时间静止" if raw / max(uniq, 1) > 50 else ""))
    print("· 详细可视化: python3 scripts/pcd_preview.py （生成俯视/侧视 PNG）")


if __name__ == "__main__":
    main()
