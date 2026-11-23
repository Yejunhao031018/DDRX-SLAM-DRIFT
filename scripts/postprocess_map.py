#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""点云后处理：给 FAST-LIVO2 / MID-360 建出的地图做"清洗"。

对 SLAM 点云常见的脏东西，按下面顺序处理（每步都可关）:

  1) 包围盒/圆柱裁剪   —— 去掉明显超出传感器量程、或不该要的区域
     · --traj-radius R  只保留轨迹周围 R 米内的点（推荐，最能去掉远处虚点）
     · --max-range  R   去掉离原点水平距离 > R 的点
     · --zmin/--zmax    去掉高度不在区间的点
  2) 统计离群点剔除 SOR —— 每个点看 K 近邻的平均距离，明显偏大的判为噪声
  3) 半径离群点剔除 ROR —— 半径 R 内邻居数 < M 的点删掉（打散孤立点簇）
  4) 体素下采样       —— 统一点间距，顺便把重复叠加的点彻底压实

用法示例:
  python3 scripts/postprocess_map.py --input map/xxx/map.ply
  python3 scripts/postprocess_map.py --input map/xxx/map.ply --traj-radius 60 --sor-k 8 --sor-std 1.0
  python3 scripts/postprocess_map.py --input map/xxx/all_raw_points.pcd --traj-radius 60 --voxel 0.05

依赖: numpy + scipy（本机 conda 环境已有）
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
             "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
             "short": "<i2", "int16": "<i2", "int": "<i4", "int32": "<i4"}


def read_ply(path):
    """读 binary PLY，返回 (xyz, 属性名列表)。自动跳过 element camera 等非顶点段。"""
    with open(path, "rb") as f:
        props = []
        n = 0
        fmt = ""
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError("PLY 头部不完整: %s" % path)
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[2])
                in_vertex = True
            elif line.startswith("element"):
                in_vertex = False
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                if len(parts) == 3:
                    props.append((parts[2], PLY_TYPES.get(parts[1], "<f4")))
            elif line == "end_header":
                break
        if not fmt.startswith("binary_little_endian"):
            raise RuntimeError("只支持 binary_little_endian 的 PLY（当前 %s）" % fmt)
        dt = np.dtype(props)
        raw = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
        names = [p[0] for p in props]
    return xyz, names


def read_pcd_xyz(path):
    """读 binary PCD 的 x y z（其余字段忽略）。"""
    from pcd_preview import read_pcd
    pts = read_pcd(path)
    return pts, []


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        return read_ply(path)[0]
    if ext == ".pcd":
        return read_pcd_xyz(path)[0]
    raise RuntimeError("只支持 .pcd / .ply，收到 %s" % ext)


def write_ply(path, pts, intensity=None):
    n = len(pts)
    has_i = intensity is not None and len(intensity) == n
    header = ["ply", "format binary_little_endian 1.0",
              "comment postprocessed by fast_livo2_ws/scripts/postprocess_map.py",
              "element vertex %d" % n,
              "property float x", "property float y", "property float z"]
    if has_i:
        header.append("property float intensity")
    header.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        cols = [pts.astype(np.float32)]
        if has_i:
            cols.append(intensity.astype(np.float32)[:, None])
        f.write(np.hstack(cols).tobytes())


def voxel_dedupe(pts, leaf):
    keys = np.floor(pts / leaf).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def stat_outlier_mask(pts, k=8, std_ratio=1.0):
    """统计离群点：K 近邻平均距离 > 均值 + std_ratio * 标准差 的判为噪声。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=k + 1, workers=-1)   # 第 0 列是自己
    mean_d = d[:, 1:].mean(axis=1)
    thr = mean_d.mean() + std_ratio * mean_d.std()
    return mean_d <= thr


def radius_outlier_mask(pts, radius, min_pts):
    """半径离群点：radius 内邻居数 < min_pts 的点删掉。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    cnt = np.array(tree.query_ball_point(pts, radius, return_length=True, workers=-1))
    return cnt >= min_pts


def traj_crop_mask(pts, poses_xy, radius):
    """只保留轨迹周围 radius 米内的点。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(poses_xy)
    d, _ = tree.query(pts[:, :2], k=1, workers=-1)
    return d <= radius


def load_poses_xy(path):
    if not path or not os.path.exists(path):
        return None
    P = np.loadtxt(path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    return P[:, 1:3]


def load_poses(path):
    if not path or not os.path.exists(path):
        return None
    P = np.loadtxt(path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    return P[:, 1:4]


def local_dz_crop(pts, poses, dz_min, dz_max):
    """按"相对最近轨迹点的高度差"裁剪。

    SLAM 建图最常见的脏东西是垂直方向的重影（地面/天花板/建筑被叠了好几层），
    用全局 z 区间裁不掉；改成 dz = z - 最近轨迹点 z 之后，就只保留传感器附近
    真正扫到的结构。返回 (保留的点, dz 数组)。
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(poses[:, :2])
    _, idx = tree.query(pts[:, :2], k=1, workers=-1)
    dz = pts[:, 2] - poses[idx, 2]
    return pts[(dz >= dz_min) & (dz <= dz_max)], dz


def report(tag, pts):
    if not len(pts):
        print("  %-10s 空" % tag)
        return
    z = pts[:, 2]
    r = np.linalg.norm(pts[:, :2], axis=1)
    print("  %-10s 点数 %10s  X[%7.1f,%7.1f] Y[%7.1f,%7.1f] Z[%6.1f,%6.1f]  "
          "水平距离中位 %6.1f m  z 中位 %5.1f m" % (
              tag, format(len(pts), ","), pts[:, 0].min(), pts[:, 0].max(),
              pts[:, 1].min(), pts[:, 1].max(), z.min(), z.max(),
              np.median(r), np.median(z)))


def main():
    ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="点云后处理（裁剪 → 去离群 → 体素化）")
    ap.add_argument("--input", required=True, help=".pcd 或 .ply")
    ap.add_argument("--poses", default=None,
                    help="lidar_poses.txt（默认为输入同目录下的同名文件）")
    ap.add_argument("--traj-radius", type=float, default=0.0,
                    help="只保留轨迹周围 R 米内的点，0=不裁剪（推荐 40~70）")
    ap.add_argument("--max-range", type=float, default=0.0,
                    help="去掉离原点水平距离 > R 的点，0=不裁剪")
    ap.add_argument("--local-dz", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="只用'相对最近轨迹点的高度差 dz'裁剪，如 --local-dz -3 8"
                         "（SLAM 垂直重影就靠它，比全局 --zmin/--zmax 有用得多）")
    ap.add_argument("--zmin", type=float, default=0.0)
    ap.add_argument("--zmax", type=float, default=0.0,
                    help="z 裁剪区间（两个都为 0 则不裁剪）")
    ap.add_argument("--sor-k", type=int, default=8,
                    help="统计离群点近邻数，0=关闭（默认 8）")
    ap.add_argument("--sor-std", type=float, default=1.0,
                    help="统计离群点阈值 = 均值 + 该系数×标准差（默认 1.0，越小删得越狠）")
    ap.add_argument("--ror-radius", type=float, default=0.0,
                    help="半径离群点半径，0=关闭")
    ap.add_argument("--ror-minpts", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.0,
                    help="体素下采样边长，0=不下采样（输入已是 0.1m 的话一般不用再下采样）")
    ap.add_argument("--out", default=None, help="输出 PLY 路径（默认 <输入>_clean.ply）")
    ap.add_argument("--no-plot", action="store_true", help="不生成预览 PNG")
    a = ap.parse_args()

    src = a.input
    if not os.path.isabs(src):
        src = os.path.join(os.getcwd(), src)
    if not os.path.exists(src):
        print("!! 找不到输入文件: %s" % src, file=sys.stderr)
        return 1
    out = a.out or os.path.splitext(src)[0] + "_clean.ply"
    poses_path = a.poses or os.path.join(os.path.dirname(src), "lidar_poses.txt")

    print("==== 点云后处理 ====")
    print("输入: %s" % src)
    pts = load_points(src)
    pts = pts[np.isfinite(pts).all(axis=1)]
    report("输入", pts)
    n0 = len(pts)

    # ---- 1) 裁剪 ----
    if a.traj_radius > 0:
        poses_xy = load_poses_xy(poses_path)
        if poses_xy is None:
            print("!! 没找到轨迹文件 %s，跳过 --traj-radius" % poses_path)
        else:
            m = traj_crop_mask(pts, poses_xy, a.traj_radius)
            pts = pts[m]
            print("  [1] 轨迹 %.0f m 内裁剪: 保留 %s (%.1f%%)" % (
                a.traj_radius, format(len(pts), ","), 100.0 * len(pts) / n0))
    if a.max_range > 0:
        m = np.linalg.norm(pts[:, :2], axis=1) <= a.max_range
        pts = pts[m]
        print("  [1] 离原点 %.0f m 内: 保留 %s" % (a.max_range, format(len(pts), ",")))
    if a.local_dz is not None:
        poses_xyz = load_poses(poses_path)
        if poses_xyz is None:
            print("!! 没找到轨迹文件 %s，跳过 --local-dz" % poses_path)
        else:
            keep, dz = local_dz_crop(pts, poses_xyz, a.local_dz[0], a.local_dz[1])
            n_before = len(pts)
            print("  [1] 局部高度带 dz∈[%.1f, %.1f] m: %s -> %s (%.1f%%)" % (
                a.local_dz[0], a.local_dz[1], format(n_before, ","),
                format(len(keep), ","), 100.0 * len(keep) / max(n_before, 1)))
            print("      dz 分位[1,50,99]: %.1f / %.1f / %.1f m" % tuple(
                np.percentile(dz, [1, 50, 99]).round(1)))
            pts = keep
    if a.zmin or a.zmax:
        lo = a.zmin if a.zmin else -np.inf
        hi = a.zmax if a.zmax else np.inf
        m = (pts[:, 2] >= lo) & (pts[:, 2] <= hi)
        pts = pts[m]
        print("  [1] z∈[%.1f, %.1f]: 保留 %s" % (lo, hi, format(len(pts), ",")))

    # ---- 2) 统计离群点 ----
    if a.sor_k > 0 and len(pts) > a.sor_k + 1:
        m = stat_outlier_mask(pts, a.sor_k, a.sor_std)
        removed = len(pts) - int(m.sum())
        pts = pts[m]
        print("  [2] 统计离群点 (K=%d, std=%.2f): 删除 %s，剩 %s" % (
            a.sor_k, a.sor_std, format(removed, ","), format(len(pts), ",")))

    # ---- 3) 半径离群点 ----
    if a.ror_radius > 0:
        m = radius_outlier_mask(pts, a.ror_radius, a.ror_minpts)
        removed = len(pts) - int(m.sum())
        pts = pts[m]
        print("  [3] 半径离群 (r=%.2f, minpts=%d): 删除 %s，剩 %s" % (
            a.ror_radius, a.ror_minpts, format(removed, ","), format(len(pts), ",")))

    # ---- 4) 体素下采样 ----
    if a.voxel > 0:
        before = len(pts)
        pts = voxel_dedupe(pts, a.voxel)
        print("  [4] 体素 %.2f m: %s -> %s" % (
            a.voxel, format(before, ","), format(len(pts), ",")))

    report("输出", pts)
    print("  总删减: %s -> %s (%.1f%%)" % (
        format(n0, ","), format(len(pts), ","), 100.0 * (n0 - len(pts)) / max(n0, 1)))

    write_ply(out, pts)
    print("已保存: %s (%.1f MB)" % (out, os.path.getsize(out) / 1e6))

    if not a.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            disp = pts if len(pts) < 2_000_000 else voxel_dedupe(pts, 0.05)
            fig, ax = plt.subplots(1, 2, figsize=(18, 9), dpi=110)
            ax[0].scatter(disp[:, 0], disp[:, 1], c=disp[:, 2], s=0.4,
                          cmap="viridis", linewidths=0, alpha=0.85)
            ax[0].set_aspect("equal"); ax[0].grid(alpha=0.2)
            ax[0].set_title("cleaned top view (X-Y), color = Z")
            ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
            ax[1].scatter(disp[:, 0], disp[:, 2], s=0.3, c="steelblue",
                          linewidths=0, alpha=0.5)
            ax[1].set_aspect("equal"); ax[1].grid(alpha=0.2)
            ax[1].set_title("cleaned side view (X-Z)")
            ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("z [m]")
            fig.tight_layout()
            png = os.path.splitext(out)[0] + "_topo.png"
            fig.savefig(png)
            print("预览图: %s" % png)
        except Exception as e:  # 画图失败不影响主流程
            print("!! 预览图生成失败: %s" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
