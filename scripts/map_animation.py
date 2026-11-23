#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一次建图结果做成"建图过程回放"动画（MP4 / GIF）。

思路：手头只有"最终合并地图 + 每帧位姿"（pcd_save/interval = -1 时就是这样），
所以用"每个点归属于离它最近的那一帧位姿"来近似它的获取时刻，
然后逐帧把地图"长出来"：颜色 = 获取时刻（深蓝=最早，亮黄=最近），
配上不断延长 的轨迹和移动的传感器光点，就能直观看到建图是怎么扫过去的。

如果跑图时存了逐关键帧点云（KF_INTERVAL），也可以 --keyframes 用真实顺序。

用法：
  python3 scripts/map_animation.py --dir map/map_1116_yjh3
  python3 scripts/map_animation.py --dir map/map_1116_yjh3 --views top3d --frames 180 --fps 18
  python3 scripts/map_animation.py --dir map/map_1116_yjh3 --no-mp4 --gif   # 只出 GIF

依赖：numpy / matplotlib / ffmpeg（本机都有）
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_map import read_ply, voxel_dedupe  # noqa: E402


def load_poses(path):
    P = np.loadtxt(path)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    return P            # t x y z qx qy qz qw


def quat_to_rot(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_keyframe_sequence(run_dir, voxel=0.15, max_per_kf=4000, max_total=300000):
    """按时间戳顺序读取逐关键帧点云，返回 (pts, owner, times, counts)。

    这是"真实逐帧"模式：每个关键帧 pcd 就是当时扫到的那一片点云（已按当时位姿
    放到世界系），所以不需要再靠"最近位姿"去猜每个点是什么时候看到的。
    """
    import glob as _glob
    from pcd_preview import read_pcd as _read_pcd
    files = []
    for f in sorted(_glob.glob(os.path.join(run_dir, "*.pcd"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            ts = float(stem)
        except ValueError:
            continue          # all_raw_points.pcd / all_downsampled_points.pcd 之类
        files.append((ts, f))
    if not files:
        return None
    print("逐关键帧模式: %d 个关键帧" % len(files))
    rng = np.random.default_rng(0)
    chunks, owner, times, counts = [], [], [], []
    total = 0
    for k, (ts, f) in enumerate(files):
        pts = _read_pcd(f)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if voxel > 0 and len(pts):
            keys = np.floor(pts / voxel).astype(np.int64)
            _, idx = np.unique(keys, axis=0, return_index=True)
            pts = pts[np.sort(idx)]
        if len(pts) > max_per_kf:
            pts = pts[rng.choice(len(pts), max_per_kf, replace=False)]
        chunks.append(pts)
        owner.append(np.full(len(pts), k, dtype=np.int64))
        times.append(ts)
        total += len(pts)
        counts.append(total)
    pts = np.vstack(chunks)
    owner = np.concatenate(owner)
    times = np.array(times)
    counts = np.array(counts)
    if total > max_total:      # 总量超上限就整体再抽稀（保持时间顺序）
        sel = np.sort(rng.choice(total, max_total, replace=False))
        pts, owner = pts[sel], owner[sel]
        counts = np.searchsorted(owner, np.arange(len(times)), side="right")
    times -= times[0]
    print("  合计 %s 点（每帧平均 %d）" % (format(len(pts), ","), len(pts) // max(len(times), 1)))
    return pts, owner, times, counts


def load_map(run_dir, pcd_or_ply, voxel):
    path = pcd_or_ply
    if path is None:
        for cand in ("all_downsampled_points.pcd", "map.ply", "all_raw_points.pcd"):
            p = os.path.join(run_dir, cand)
            if os.path.exists(p):
                path = p
                break
    if path is None or not os.path.exists(path):
        raise RuntimeError("找不到点云文件（all_downsampled_points.pcd / map.ply）")
    print("读取点云: %s" % path)
    if path.lower().endswith(".ply"):
        pts = read_ply(path)[0]
    else:
        from pcd_preview import read_pcd
        pts = read_pcd(path)
    pts = pts[np.isfinite(pts).all(axis=1)]
    print("  原始点数 %s" % format(len(pts), ","))
    if voxel > 0:
        pts = voxel_dedupe(pts, voxel)
        print("  体素 %.2f m 降采样 -> %s 点" % (voxel, format(len(pts), ",")))
    return pts


def main():
    ap = argparse.ArgumentParser(description="建图过程回放动画")
    ap.add_argument("--dir", default="map/map_1116_yjh3", help="一次运行目录")
    ap.add_argument("--cloud", default=None, help="指定点云（默认自动找该目录下的）")
    ap.add_argument("--poses", default=None, help="指定位姿文件（默认 <dir>/lidar_poses.txt）")
    ap.add_argument("--out", default=None, help="输出 MP4 路径（默认 <dir>/mapping_replay.mp4）")
    ap.add_argument("--voxel", type=float, default=0.25, help="动画用点云体素 (m)")
    ap.add_argument("--frames", type=int, default=160, help="总帧数")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--max-points", type=int, default=250000, help="渲染点数上限（超出再抽稀）")
    ap.add_argument("--views", choices=["top3d", "top", "3d"], default="top3d")
    ap.add_argument("--tail", type=float, default=8.0, help="传感器尾部轨迹高亮长度（秒）")
    ap.add_argument("--no-mp4", action="store_true")
    ap.add_argument("--gif", action="store_true", help="额外输出 GIF（小尺寸）")
    ap.add_argument("--frames-dir", default=None,
                    help="把逐帧 PNG 保留到这个目录（调试/做幻灯片用）")
    ap.add_argument("--rotate", type=float, default=0.0,
                    help="3D 相机在整个动画里转多少度（默认 0=固定机位，最能看出地图生长）")
    ap.add_argument("--elev", type=float, default=38.0, help="3D 相机俯角")
    ap.add_argument("--azim", type=float, default=-62.0, help="3D 相机方位角")
    ap.add_argument("--point-size", type=float, default=2.2, help="点大小")
    ap.add_argument("--source", choices=["auto", "keyframes", "merged"], default="auto",
                    help="auto=目录里有逐关键帧 pcd 就用它（真实逐帧），否则用合并地图近似")
    ap.add_argument("--kf-voxel", type=float, default=0.15,
                    help="逐关键帧模式下的体素（每个关键帧先各自去重）")
    a = ap.parse_args()

    run_dir = a.dir
    poses_path = a.poses or os.path.join(run_dir, "lidar_poses.txt")
    P = load_poses(poses_path)
    tstamp, pos = P[:, 0], P[:, 1:4]
    t_rel = tstamp - tstamp[0]
    print("位姿: %d 帧, 时长 %.1f s, 路程 %.1f m" % (
        len(P), t_rel[-1], np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()))

    # ---- 数据来源：优先用逐关键帧点云（真实逐帧），否则退回合并地图近似 ----
    use_kf = (a.source == "keyframes") or (
        a.source == "auto" and load_keyframe_sequence(run_dir, voxel=-1, max_total=10**12) is None
    )
    if a.source == "auto":
        import glob as _g
        has_kf = any(os.path.splitext(os.path.basename(f))[0].replace(".", "").isdigit()
                     for f in _g.glob(os.path.join(run_dir, "*.pcd")))
        use_kf = has_kf
    if use_kf:
        seq = load_keyframe_sequence(run_dir, voxel=a.kf_voxel, max_total=a.max_points)
        if seq is None:
            raise RuntimeError("没找到逐关键帧 pcd，请用 --source merged 走合并地图近似")
        pts_sorted, owner_sorted, kf_times, kf_counts = seq
        n_kf = len(kf_times)
        # 帧序列：关键帧数量可再按 --frames 采样（默认全用）
        if a.frames and a.frames < n_kf:
            kid = np.linspace(0, n_kf - 1, a.frames).astype(int)
        else:
            kid = np.arange(n_kf)
        n_frames = len(kid)
        counts = kf_counts[kid]
        # 时间轴与当前位置：用离该关键帧时刻最近的位姿帧
        frame_t = kf_times[kid]
        frame_kid = np.clip(np.searchsorted(t_rel, frame_t).astype(int), 0, len(P) - 1)
        t_end = float(t_rel[-1])
        print("数据: %d 个关键帧 -> %d 帧动画, %s 点" % (
            n_kf, n_frames, format(len(pts_sorted), ",")))
    else:
        pts = load_map(run_dir, a.cloud, a.voxel)
        if len(pts) > a.max_points:
            sel = np.random.default_rng(0).choice(len(pts), a.max_points, replace=False)
            pts = pts[np.sort(sel)]
            print("  再抽稀到 %s 点" % format(len(pts), ","))
        print("标注每个点的获取时刻（按最近位姿近似）...")
        tree = cKDTree(pos[:, :2])
        _, owner = tree.query(pts[:, :2], k=1, workers=-1)
        order = np.argsort(owner, kind="stable")
        pts_sorted, owner_sorted = pts[order], owner[order]
        n_frames = a.frames
        frame_kid = np.linspace(0, len(P) - 1, n_frames).astype(int)
        counts = np.searchsorted(owner_sorted, frame_kid, side="right")
        frame_t = t_rel[frame_kid]
        t_end = float(t_rel[-1])
        print("  完成")

    pts_all = pts_sorted                     # 统一用"已排序的渲染点"做范围统计
    zmin, zmax = np.percentile(pts_all[:, 2], [0.5, 99.5])
    xy_c = pos[:, :2].mean(axis=0)
    # 视野范围取"点云范围"和"轨迹范围"的并集，别把地图外沿裁掉
    px = np.percentile(pts_all[:, 0], [1, 99])
    py = np.percentile(pts_all[:, 1], [1, 99])
    tx = [pos[:, 0].min(), pos[:, 0].max()]
    ty = [pos[:, 1].min(), pos[:, 1].max()]
    xmin, xmax = min(px[0], tx[0]) - 2, max(px[1], tx[1]) + 2
    ymin, ymax = min(py[0], ty[0]) - 2, max(py[1], ty[1]) + 2
    span = max(xmax - xmin, ymax - ymin)
    r = 0.5 * span * 1.02
    xy_c = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)])

    import matplotlib
    matplotlib.use("Agg")
    # 中文字体（本机有 Noto Sans CJK / Droid Sans Fallback）
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback",
                                             "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    # ---- rviz 风格：深色背景 + 彩色点 ----
    BG = "#0b0e13"
    FG = "#d8dde6"
    fig = plt.figure(figsize=(17, 8.6), dpi=a.dpi, facecolor=BG)
    if a.views == "top3d":
        ax_top = fig.add_axes([0.035, 0.075, 0.40, 0.82], facecolor=BG)
        ax3d = fig.add_axes([0.46, 0.02, 0.45, 0.92], projection="3d", facecolor=BG)
        panels = [ax_top, ax3d]
    elif a.views == "3d":
        ax3d = fig.add_axes([0.02, 0.02, 0.86, 0.92], projection="3d", facecolor=BG)
        panels = [ax3d]
    else:
        ax_top = fig.add_axes([0.05, 0.07, 0.82, 0.84], facecolor=BG)
        panels = [ax_top]

    artists = {}
    cmap = "turbo"
    for ax in panels:
        is3d = getattr(ax, "name", "") == "3d"
        if is3d:
            sc = ax.scatter(pts_sorted[:5, 0], pts_sorted[:5, 1], pts_sorted[:5, 2],
                            c=owner_sorted[:5].astype(float), cmap=cmap,
                            s=a.point_size, linewidths=0, depthshade=False,
                            vmin=0, vmax=len(P) - 1)
            ln, = ax.plot([], [], [], color="#ff5a45", lw=2.0, alpha=0.95)
            dot, = ax.plot([], [], [], "o", color="#ff2d1a", ms=9,
                           mec="white", mew=1.2)
            ax.set_xlim(xy_c[0] - r, xy_c[0] + r)
            ax.set_ylim(xy_c[1] - r, xy_c[1] + r)
            zlo, zhi = np.percentile(pts_all[:, 2], [0.5, 99.5])
            zpad = max(2.0, 0.15 * (zhi - zlo))
            ax.set_zlim(zlo - zpad, zhi + zpad)
            try:
                # 长宽比按数据真实比例，避免点云被压成薄片
                ax.set_box_aspect((1, 1, max(0.10, min(0.5, (zhi - zlo + 2 * zpad) / span))))
            except Exception:
                pass
            ax.set_xlabel("x [m]", color=FG, fontsize=9)
            ax.set_ylabel("y [m]", color=FG, fontsize=9)
            ax.set_zlabel("z [m]", color=FG, fontsize=9)
            ax.tick_params(colors=FG, labelsize=8)
            for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
                pane.set_pane_color((0.04, 0.05, 0.07, 1.0))
                pane.label.set_color(FG)
            ax.grid(True, color="#1b2230", alpha=0.35)
            ax.set_title("3D 视图", color=FG, fontsize=10)
        else:
            sc = ax.scatter(pts_sorted[:5, 0], pts_sorted[:5, 1],
                            c=owner_sorted[:5].astype(float), cmap=cmap,
                            s=a.point_size, linewidths=0, vmin=0, vmax=len(P) - 1)
            ln, = ax.plot([], [], color="#ff5a45", lw=2.0, alpha=0.95)
            dot, = ax.plot([], [], "o", color="#ff2d1a", ms=10,
                           mec="white", mew=1.2)
            ax.set_aspect("equal")
            ax.set_xlim(xy_c[0] - r, xy_c[0] + r)
            ax.set_ylim(xy_c[1] - r, xy_c[1] + r)
            ax.set_xlabel("x [m]", color=FG, fontsize=9)
            ax.set_ylabel("y [m]", color=FG, fontsize=9)
            ax.tick_params(colors=FG, labelsize=8)
            ax.grid(alpha=0.35, color="#2a3242")
            for sp in ax.spines.values():
                sp.set_color("#39445a")
            ax.set_title("俯视图（X-Y）", color=FG, fontsize=10)
        artists[ax] = (sc, ln, dot)

    # 色条（建图时刻）
    cax = fig.add_axes([0.925, 0.16, 0.013, 0.66], facecolor=BG)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=t_end))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("建图时刻 [s]   深紫=最早 → 红=最近", color=FG, fontsize=9)
    cb.ax.tick_params(colors=FG, labelsize=8)
    cb.outline.set_edgecolor("#39445a")

    fig.text(0.5, 0.975, "FAST-LIVO2 / MID-360 建图过程回放 — %s" % (
        os.path.basename(run_dir.rstrip("/"))), color=FG, fontsize=14, ha="center")
    info = fig.text(0.035, 0.945, "", fontsize=11, color="#8be9a0", family="monospace")

    if a.frames_dir:
        tmpdir = a.frames_dir
        os.makedirs(tmpdir, exist_ok=True)
        keep_frames = True
    else:
        tmpdir = tempfile.mkdtemp(prefix="map_anim_")
        keep_frames = False
    print("渲染 %d 帧到 %s ..." % (n_frames, tmpdir))
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    for fi, (kid, cnt) in enumerate(zip(frame_kid, counts)):
        reveal = max(cnt, 5)
        for ax, (sc, ln, dot) in artists.items():
            is3d = getattr(ax, "name", "") == "3d"
            if is3d:
                ax.view_init(elev=a.elev,
                             azim=a.azim + a.rotate * fi / max(n_frames - 1, 1))
                # matplotlib 3.8 里对 3D scatter 直接改 _offsets3d 不会生效
                # （内部深度缓存 _vzs 长度不一致），所以每帧重建一次集合
                sc.remove()
                sc = ax.scatter(pts_sorted[:reveal, 0], pts_sorted[:reveal, 1],
                                pts_sorted[:reveal, 2],
                                c=owner_sorted[:reveal].astype(float), cmap=cmap,
                                s=a.point_size, linewidths=0, depthshade=False,
                                vmin=0, vmax=len(P) - 1)
                artists[ax] = (sc, ln, dot)
            else:
                sc.set_offsets(pts_sorted[:reveal, :2])
                sc.set_array(owner_sorted[:reveal].astype(float))
            k0 = max(0, int(np.searchsorted(t_rel, t_rel[kid] - a.tail)))
            if is3d:
                ln.set_data_3d(pos[k0:kid + 1, 0], pos[k0:kid + 1, 1], pos[k0:kid + 1, 2])
                dot.set_data_3d([pos[kid, 0]], [pos[kid, 1]], [pos[kid, 2]])
            else:
                ln.set_data(pos[k0:kid + 1, 0], pos[k0:kid + 1, 1])
                dot.set_data([pos[kid, 0]], [pos[kid, 1]])
        info.set_text("t = %5.1f s / %.0f s   里程 %6.1f m   已建图 %s 点" % (
            frame_t[fi], t_end, dist[kid], format(reveal, ",")))
        fig.savefig(os.path.join(tmpdir, "f_%04d.png" % fi))
        if fi % 20 == 0:
            print("  %d/%d" % (fi + 1, n_frames))
    plt.close(fig)

    out_mp4 = a.out or os.path.join(run_dir, "mapping_replay.mp4")
    if not a.no_mp4:
        # 注意：libx264 要求宽高都是偶数（matplotlib 出来的图高可能是奇数）
        cmd = ["ffmpeg", "-y", "-framerate", str(a.fps), "-i",
               os.path.join(tmpdir, "f_%04d.png"),
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_mp4]
        print("编码 MP4 ...")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print("已生成: %s (%.1f MB)" % (out_mp4, os.path.getsize(out_mp4) / 1e6))

    if a.gif:
        out_gif = os.path.splitext(out_mp4)[0] + ".gif"
        cmd = ["ffmpeg", "-y", "-framerate", str(max(a.fps // 2, 6)), "-i",
               os.path.join(tmpdir, "f_%04d.png"), "-vf", "scale=900:-1:flags=lanczos,split[a][b];"
               "[a]palettegen[p];[b][p]paletteuse", out_gif]
        print("编码 GIF ...")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print("已生成: %s (%.1f MB)" % (out_gif, os.path.getsize(out_gif) / 1e6))

    if not keep_frames:
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        print("逐帧 PNG 保留在: %s" % tmpdir)
    print("完成。播放:  mpv %s   或  xdg-open %s" % (out_mp4, out_mp4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
