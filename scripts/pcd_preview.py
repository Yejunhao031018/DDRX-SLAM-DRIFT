#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 FAST-LIVO2 输出的 PCD 渲染成俯视/侧视 PNG，方便快速核对建图效果。

用法:
    python3 scripts/pcd_preview.py                       # 默认读 Log/pcd/all_raw_points.pcd
    python3 scripts/pcd_preview.py map.pcd out.png 0.05  # 指定文件/输出/分辨率

不依赖 ROS 与 PCL，只用 numpy + matplotlib（conda 环境自带即可）。
"""
import sys
import os
import numpy as np

FIELDS_DTYPE = {
    "F": {4: "f4", 8: "f8"},
    "I": {1: "i1", 2: "i2", 4: "i4", 8: "i8"},
    "U": {1: "u1", 2: "u2", 4: "u4", 8: "u8"},
}


def read_pcd(path):
    """读取 ascii/binary/binary_compressed 之外的常规 PCD，返回 (N,3) float 数组。"""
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
                data_type = value.strip().lower()
                break
        if data_type != "binary":
            raise RuntimeError("仅支持 DATA binary 的 PCD（当前: %s）" % data_type)

        fields = header["FIELDS"].split()
        sizes = [int(s) for s in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(c) for c in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        npoints = int(header["POINTS"])

        dtype = np.dtype([(name, FIELDS_DTYPE[t][s], (c,) if c > 1 else ())
                          for name, t, s, c in zip(fields, types, sizes, counts)])
        raw = np.frombuffer(f.read(dtype.itemsize * npoints), dtype=dtype, count=npoints)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    return xyz


def write_pcd_binary(path, pts):
    """把 (N,3) 点云写成 binary PCD（x y z intensity，intensity 填 0）。"""
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        "WIDTH %d\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS %d\n"
        "DATA binary\n" % (n, n)
    )
    data = np.zeros((n, 4), dtype=np.float32)
    data[:, :3] = pts.astype(np.float32)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def read_pcd_full(path):
    """读取 PCD 保存的全部字段（含 intensity），返回 numpy 结构化数组。"""
    with open(path, "rb") as f:
        header = {}
        data_type = None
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
                data_type = value.strip().lower()
                break
        if data_type != "binary":
            raise RuntimeError("仅支持 DATA binary 的 PCD")
        fields = header["FIELDS"].split()
        sizes = [int(s) for s in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(c) for c in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        npoints = int(header["POINTS"])
        dtype = np.dtype([(name, FIELDS_DTYPE[t][s], (c,) if c > 1 else ())
                          for name, t, s, c in zip(fields, types, sizes, counts)])
        return np.frombuffer(f.read(dtype.itemsize * npoints), dtype=dtype, count=npoints)


def main():
    ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pcd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ws, "src/FAST-LIVO2/Log/pcd/all_raw_points.pcd")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(pcd), "preview_topo.png")
    res = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05  # 每像素米数

    pts = read_pcd(pcd)
    pts = pts[np.isfinite(pts).all(axis=1)]
    print("点数: %d" % len(pts))
    print("范围 X[%.2f, %.2f] Y[%.2f, %.2f] Z[%.2f, %.2f]" % (
        pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
        pts[:, 2].min(), pts[:, 2].max()))

    # 若同目录有 lidar_poses.txt，顺带统计轨迹长度（判断扫描覆盖范围）
    pose_file = os.path.join(os.path.dirname(pcd), "lidar_poses.txt")
    traj = None
    if os.path.exists(pose_file):
        poses = np.loadtxt(pose_file, usecols=(1, 2, 3))
        if poses.ndim == 1:
            poses = poses.reshape(1, -1)
        traj = poses
        seg = np.linalg.norm(np.diff(poses, axis=0), axis=1)
        print("轨迹点数: %d  路径长度: %.2f m  起终点距离: %.2f m" % (
            len(poses), seg.sum(), np.linalg.norm(poses[-1] - poses[0])))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 绘制前做体素降采样（点太多时散点图会很慢且糊成一片；统计量仍用全量点）
    disp = pts
    voxel = 0.05
    if len(pts) > 1_500_000:
        keys = np.floor(pts / voxel).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        disp = pts[keep]
        print("绘制用体素降采样(%.2fm): %d -> %d 点" % (voxel, len(pts), len(disp)))

    # 可选：把降采样后的点云另存一份，便于 pcl_viewer / CloudCompare 快速打开
    ds_path = os.path.join(os.path.dirname(pcd), "all_raw_points_ds.pcd")
    write_pcd_binary(ds_path, disp)
    print("降采样点云已保存:", ds_path)

    fig, axes = plt.subplots(1, 2, figsize=(18, 9), dpi=110)

    # 俯视图 (x-y)，按高度着色
    ax = axes[0]
    ax.scatter(disp[:, 0], disp[:, 1], c=disp[:, 2], s=0.4, cmap="viridis",
               linewidths=0, alpha=0.8)
    if traj is not None and len(traj) > 1:
        ax.plot(traj[:, 0], traj[:, 1], color="red", linewidth=1.2, alpha=0.9,
                label="trajectory")
        ax.legend(loc="upper right", markerscale=6)
    ax.set_aspect("equal")
    ax.set_title("Top view (X-Y), colored by Z (m)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2)

    # 侧视图 (x-z)
    ax = axes[1]
    ax.scatter(disp[:, 0], disp[:, 2], s=0.3, c="steelblue", linewidths=0, alpha=0.5)
    ax.set_aspect("equal")
    ax.set_title("Side view (X-Z)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out)
    print("已保存:", out)


if __name__ == "__main__":
    main()
