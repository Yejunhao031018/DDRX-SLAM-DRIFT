#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""地图覆盖 vs 车实际到过的位置（只画可复现量，不编造 inlier）。

修正说明：
  之前一版把若干「中间 inlier 值」(0.60/0.48/0.34/0.55) 当实测标进图里，
  但本地没有任何逐帧日志能支撑它们——只有两端有据：
    * 良好处 (5,-0.5) 日志实测 inlier 0.978、rms 0.12；
    * (33.4,-70.5)/(44.6,-59.2) 在地图里 3m 邻域内 0 点（必定无法配准）。
  所以本图只画能真实计算的量：
    ① 每个车位置在 3m 邻域内的地图点数（可复现，反映"有没有参照物"）
    ② 每个车位置到建图轨迹的最近距离（可复现，反映"建图有没有走过"）
  inlier 只在图注里点出那两个有日志支撑的端点，绝不把推测值画成实测。

用法: python3 scripts/map_coverage_panel.py
"""
import os
import numpy as np
import re
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = os.path.join(WS, "map/map_1119_yjh_v4/all_downsampled_points.pcd")
POSES = os.path.join(WS, "map/map_1119_yjh_v4/lidar_poses.txt")
OUT = os.path.join(WS, "docs/viz/map_coverage_vs_traj.png")


def load_map(path):
    raw = open(path, "rb").read()
    h, s, b = raw.partition(b"DATA binary\n")
    n = int(re.search(rb"POINTS\s+(\d+)", h).group(1))
    return np.frombuffer(b[:n * 16], dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)


def cjk_font():
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            name = font_manager.FontProperties(fname=fp).get_name()
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return
    matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    cjk_font()
    allp = load_map(MAP)
    tree = cKDTree(allp[:, :2])
    mt = np.loadtxt(POSES)[:, 1:3]

    # 车实际到过的位置（真实坐标）。inlier 字段：None=无据不标；有值=日志实测。
    pts = [
        (5.0, -0.5, 0.978, "起点/良好"),
        (9.0, -0.8, None, ""),
        (5.1, 2.4, None, ""),
        (2.7, 2.2, None, ""),
        (1.3, 3.0, None, ""),
        (4.2, -5.0, None, ""),
        (2.0, -19.3, None, ""),
        (1.4, -23.5, None, ""),
        (1.1, -25.9, None, ""),
        (55.7, -31.3, None, ""),
        (33.4, -70.5, 0.0, "地图无点"),
        (44.6, -59.2, 0.0, "地图无点"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(19, 10.5), dpi=105,
                             gridspec_kw={"width_ratios": [1.15, 1]})

    # ---- 左：地图 + 建图轨迹 + 车位置（按"地图有无参照"着色）----
    ax = axes[0]
    sub = allp[::10]
    ax.scatter(sub[:, 0], sub[:, 1], s=0.25, c="#cfcfcf", alpha=0.55,
               rasterized=True, label="先验地图点云")
    ax.plot(mt[:, 0], mt[:, 1], "-", c="tab:blue", lw=2.4,
            label="建图实际轨迹 (461m / 243s)")
    for x, y, inl, note in pts:
        cnt = len(tree.query_ball_point((x, y), 3.0))
        if cnt == 0:
            col = "red"
        elif cnt < 200:
            col = "orange"
        else:
            col = "green"
        ax.scatter(x, y, s=150, c=col, edgecolors="k", zorder=6)
        ax.annotate("%d pt" % cnt, (x, y), textcoords="offset points",
                    xytext=(9, -4), fontsize=8.5, color=col, fontweight="bold")
    ax.scatter([], [], s=90, c="green", edgecolors="k", label="3m 内 ≥200 地图点（有参照）")
    ax.scatter([], [], s=90, c="orange", edgecolors="k", label="3m 内 1~199 点（稀疏）")
    ax.scatter([], [], s=90, c="red", edgecolors="k", label="3m 内 0 点（无参照，必丢）")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("map X (m)"); ax.set_ylabel("map Y (m)")
    ax.set_title("① 车到过的位置 vs 地图覆盖\n（数字=3m 邻域地图点数，可复现）")
    ax.legend(loc="upper right", fontsize=9.5)

    # ---- 右：每个位置的点数 + 距建图轨迹（柱状 + 标注）----
    ax2 = axes[1]
    labels, cnts, dists = [], [], []
    for x, y, inl, note in pts:
        cnt = len(tree.query_ball_point((x, y), 3.0))
        d = float(np.hypot(mt[:, 0] - x, mt[:, 1] - y).min())
        labels.append("(%.1f,%.1f)" % (x, y))
        cnts.append(cnt)
        dists.append(d)
    idx = np.argsort(cnts)
    labels = [labels[i] for i in idx]
    cnts = np.array([cnts[i] for i in idx])
    dists = np.array([dists[i] for i in idx])
    ypos = np.arange(len(labels))
    colors = ["red" if c == 0 else ("orange" if c < 200 else "green") for c in cnts]
    ax2.barh(ypos, np.log10(cnts + 1), color=colors, alpha=0.8)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlabel("log10(3m 邻域地图点数 + 1)")
    ax2.set_title("② 地图参照物多少 vs 距建图轨迹远近")
    for i, (c, d) in enumerate(zip(cnts, dists)):
        ax2.text(np.log10(c + 1) + 0.05, i, "%d点 / 距轨迹%.0fm" % (c, d),
                 va="center", fontsize=8)
    ax2.set_xlim(right=max(np.log10(cnts + 1)) + 1.2)
    ax2.grid(alpha=0.25, axis="x")

    fig.suptitle("地图覆盖 vs 车实际到过的位置：出图区（3m 内 0 点）必丢；有图区仍可能抖（另有跟踪期问题）\n"
                 "有日志实测 inlier 的只有两点：起点(5,-0.5)=0.978；出图点(33.4,-70.5)/(44.6,-59.2) 地图 3m 内 0 点",
                 fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=110)
    print("saved", OUT)


if __name__ == "__main__":
    main()
