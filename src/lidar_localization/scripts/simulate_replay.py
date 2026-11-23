#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实回放仿真：从地图目录回放【真实关键帧 + 真实轨迹】，加跨会话偏移 T_offset，
让定位节点在"真实扫描、真实轨迹"上重新全局定位 + 连续跟踪。

相比 simulate_lio.py（圆形 + 透明球扫描 + 自动挑好收敛圆心），本版本：
  * 用真实关键帧 PCD（线视、有噪声、含玻璃幕墙难区域）
  * 用真实轨迹（lidar_poses.txt）
  * 支持 --init-err-xyz / --init-err-yaw 注入初始位姿误差
  * 支持 --teleport-at/--teleport-dxyz 注入一次"里程跳变"（默认只跳 odom，GT 不动）
  * 支持 --drift-mode：注入时变 LIO 世界系漂移（smooth 单调累积 / randomwalk 平滑游走），
    位姿和点云一起漂、GT 不动；绿线/黄线的差就是定位层跟踪漂移的残差
  * 支持 --start-at 跳过开头静止段，支持等待 /localization/ready 握手（不再丢前 N 帧）
  * 支持 --scan-mode render：按球面 z-buffer 从先验地图渲染"类 MID-360"扫描
    （遮挡 + 量程 + 视场 + 噪声 + 丢点），比"直接回放建图关键帧"更接近真实传感器
  * 自动评测 ATE（位置 RMSE / 中位 / p95 / max + yaw 误差 + 跳变后收敛时间），
    可 --out-csv 导出逐帧误差

注意：--scan-mode keyframe 的扫描点来自建这张图的同一场会话，地图里本来就有这些点，
      所以 inlier/ATE 会偏乐观（这是"配准自检"而不是独立定位评测）。要做独立评测，
      请用 --scan-mode render，或更好：用另一场会话录制的扫描对这个地图。

用法：
  roslaunch lidar_localization sim_replay.launch \
      map_dir:=$PWD/map/map_1119_yjh_v4 max_frames:=300
  或直接：
  rosrun lidar_localization simulate_replay.py --map-dir map/map_1119_yjh_v4 --max-frames 300
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_localizer as M
import build_scan_context as B


def load_replay(map_dir, max_frames, step, start_at=0):
    """返回 [(stamp, T_body_map, scan_map_pts), ...]，按时间排序。

    start_at 先于 max_frames 生效：--start-at 80 --max-frames 200 表示
    从第 80 帧起回放 200 帧（而不是先截 200 再切 80）。
    """
    pose_path = os.path.join(map_dir, "lidar_poses.txt")
    poses = B.parse_poses(pose_path)
    pcds = sorted([f for f in glob.glob(os.path.join(map_dir, "*.pcd"))
                   if "all_" not in os.path.basename(f)])
    if not pcds:
        raise RuntimeError("没有关键帧 PCD: %s" % map_dir)
    pcds = pcds[::step]
    if start_at > 0:
        pcds = pcds[start_at:]
    if max_frames > 0:
        pcds = pcds[:max_frames]
    frames = []
    for f in pcds:
        ts = float(os.path.basename(f)[:-4])
        best = min(poses, key=lambda p: abs(p[0] - ts))
        frames.append((best[0], best[1], M.read_pcd_xyz(f)))
    frames.sort(key=lambda x: x[0])
    return frames


def render_scan(map_pts, T_body_map, max_range=40.0, az_res_deg=0.4, el_res_deg=2.0,
                noise=0.02, dropout=0.2, min_el_deg=-7.0, max_el_deg=52.0,
                rng=None):
    """从先验地图按球面 z-buffer 渲染一帧扫描，返回 map 系点云。

    - 只保留每个 (方位,俯仰) 角度格里最近的点 → 模拟遮挡；
    - 加量程 / 俯仰视场；
    - 加高斯测距噪声 + 随机丢点。
    这样扫描不再"恰好是地图里那些点"，inlier/rms 才有意义。
    """
    if rng is None:
        rng = np.random.default_rng(0)
    p = M.transform_pts(M.t_inverse(T_body_map), map_pts)     # 机体系
    r = np.linalg.norm(p, axis=1)
    ok = (r > 0.5) & (r < max_range)
    p, r = p[ok], r[ok]
    if len(p) < 50:
        return np.zeros((0, 3))
    az = np.arctan2(p[:, 1], p[:, 0])
    el = np.arcsin(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0))
    el_min, el_max = math.radians(min_el_deg), math.radians(max_el_deg)
    ok = (el >= el_min) & (el <= el_max)
    p, r, az, el = p[ok], r[ok], az[ok], el[ok]
    if len(p) < 50:
        return np.zeros((0, 3))
    az_res = math.radians(az_res_deg)
    el_res = math.radians(el_res_deg)
    ia = np.floor((az + math.pi) / az_res).astype(np.int64)
    ie = np.floor((el - el_min) / el_res).astype(np.int64)
    n_el = int((el_max - el_min) / el_res) + 2
    key = ia * n_el + ie
    order = np.argsort(r)                        # 每格只留最近点 = 遮挡
    _, first = np.unique(key[order], return_index=True)
    pts = p[order[first]]
    if noise > 0:
        pts = pts + rng.normal(0.0, noise, pts.shape)
    if dropout > 0:
        pts = pts[rng.random(len(pts)) >= dropout]
    return M.transform_pts(T_body_map, pts)      # 回到 map 系


def _yaw_of_msg(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _stats(errs):
    if not len(errs):
        return None
    e = np.asarray(errs, dtype=float)
    return {
        "n": int(len(e)),
        "mean": float(e.mean()),
        "median": float(np.median(e)),
        "rmse": float(np.sqrt(np.mean(e * e))),
        "p95": float(np.percentile(e, 95)),
        "max": float(e.max()),
        "first20": float(e[:20].mean()),
        "last20": float(e[-20:].mean()),
    }


def _smoothstep(x):
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _drift_offsets(mode, t, amp_xy, amp_yaw, period, cfg=None):
    """返回注入到 camera_init 的漂移 (dx, dy, dyaw_deg)；t=0 时恒为 0。

    smooth    : 在 period 秒内平滑累积到 (amp_xy, 0.5*amp_xy, amp_yaw)，之后保持；
                模拟 LIO 世界系随里程累积的单调漂移。
    randomwalk: 多个不同频率正弦叠加的平滑游走，幅度约 ±(amp_xy, amp_xy, amp_yaw)；
                比单调漂移更像真实 LIO 的随机游走，且不会无限发散。
    """
    if mode == "none":
        return 0.0, 0.0, 0.0
    period = max(float(period), 1e-6)
    if mode == "smooth":
        s = _smoothstep(t / period)
        return amp_xy * s, 0.5 * amp_xy * s, amp_yaw * s
    # randomwalk：sin 零相位保证 t=0 时为 0；cfg 由启动时按 seed 生成
    w = 2.0 * math.pi / period
    c = cfg or {}
    fx, gx = c.get("fx", 0.7), c.get("gx", 1.9)
    fy, gy = c.get("fy", 1.1), c.get("gy", 2.3)
    fz, gz = c.get("fz", 0.9), c.get("gz", 1.7)
    dx = amp_xy * (0.6 * math.sin(fx * w * t) + 0.4 * math.sin(gx * w * t))
    dy = amp_xy * (0.5 * math.sin(fy * w * t) + 0.3 * math.sin(gy * w * t))
    dyaw = amp_yaw * (0.7 * math.sin(fz * w * t) + 0.3 * math.sin(gz * w * t))
    return dx, dy, dyaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", default="", help="地图目录（含关键帧 PCD + lidar_poses.txt）")
    ap.add_argument("--prior-map", default="", help="先验地图 PCD（render 模式用；默认 map-dir/all_downsampled_points.pcd）")
    ap.add_argument("--max-frames", type=int, default=0, help="最多回放多少帧（0=全部）")
    ap.add_argument("--step", type=int, default=2, help="抽帧间隔（每 N 个关键帧取 1）")
    ap.add_argument("--start-at", type=int, default=0, help="从第 N 帧开始回放（跳过开头静止段）")
    ap.add_argument("--hz", type=float, default=5.0, help="播放频率")
    ap.add_argument("--offset-yaw", type=float, default=5.0)
    ap.add_argument("--offset-xyz", default="0.3,0.2,0.0")
    ap.add_argument("--init-err-xyz", default="0.3,0,0", help="初始位姿注入的平移误差(m)")
    ap.add_argument("--init-err-yaw", type=float, default=0.0, help="初始位姿注入的航向误差(deg)")
    ap.add_argument("--teleport-at", type=int, default=-1, help="在第 N 帧注入一次跳变（<0关闭）")
    ap.add_argument("--teleport-dxyz", default="2.0,0,0", help="跳变平移量(m)")
    ap.add_argument("--teleport-mode", choices=("odom", "gt", "none"), default="odom",
                    help="odom=只跳里程（测抗跳变/纠回，推荐）；gt=GT+里程一起跳（旧行为，仅压测）")
    ap.add_argument("--scan-mode", choices=("keyframe", "render"), default="keyframe",
                    help="keyframe=回放建图关键帧（自匹配，偏乐观）；render=按传感器模型渲染（推荐）")
    ap.add_argument("--render-voxel", type=float, default=0.20, help="render 用先验地图体素(m)")
    ap.add_argument("--render-range", type=float, default=40.0, help="render 量程(m)")
    ap.add_argument("--render-az-res", type=float, default=0.4, help="render 方位分辨率(deg)")
    ap.add_argument("--render-el-res", type=float, default=2.0, help="render 俯仰分辨率(deg)")
    ap.add_argument("--render-noise", type=float, default=0.02, help="render 测距噪声(m)")
    ap.add_argument("--render-dropout", type=float, default=0.20, help="render 丢点比例")
    ap.add_argument("--render-min-el", type=float, default=-7.0, help="render 最小俯仰(deg)")
    ap.add_argument("--render-max-el", type=float, default=52.0, help="render 最大俯仰(deg)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drift-mode", choices=("none", "smooth", "randomwalk"), default="none",
                    help="注入 LIO 世界系漂移：none|smooth(单调累积)|randomwalk(平滑游走)")
    ap.add_argument("--drift-xy", type=float, default=1.0,
                    help="漂移平移幅度(m)：smooth=最大累积量，randomwalk=约最大幅度")
    ap.add_argument("--drift-yaw", type=float, default=1.0, help="漂移航向幅度(deg)")
    ap.add_argument("--drift-period", type=float, default=120.0,
                    help="漂移周期(s，按轨迹时间；smooth 在此时间内累积到最大)")
    ap.add_argument("--drift-seed", type=int, default=0, help="randomwalk 的随机种子")
    ap.add_argument("--wait-ready", type=int, default=1, help="1=等 /localization/ready 后再开始（推荐）")
    ap.add_argument("--ready-timeout", type=float, default=60.0)
    ap.add_argument("--out-csv", default="", help="逐帧误差 CSV 输出路径")
    args, _ = ap.parse_known_args()

    import rospy
    import tf2_ros
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header, Bool
    import sensor_msgs.point_cloud2 as pc2

    rospy.init_node("simulate_replay")
    tfb = tf2_ros.TransformBroadcaster()
    if not args.map_dir or not os.path.isdir(args.map_dir):
        rospy.logerr("[simulate_replay] 缺 --map-dir")
        return 1

    rospy.loginfo("[simulate_replay] 加载 %s ...", args.map_dir)
    frames = load_replay(args.map_dir, args.max_frames, max(1, args.step), args.start_at)
    if not frames:
        rospy.logerr("[simulate_replay] 没有可回放帧")
        return 1
    rospy.loginfo("[simulate_replay] 回放 %d 帧（start_at=%d, scan_mode=%s）",
                  len(frames), args.start_at, args.scan_mode)

    render_map = None
    if args.scan_mode == "render":
        pm = args.prior_map or os.path.join(args.map_dir, "all_downsampled_points.pcd")
        if not os.path.exists(pm):
            rospy.logerr("[simulate_replay] render 模式缺先验地图: %s", pm)
            return 1
        rospy.loginfo("[simulate_replay] 加载渲染地图 %s ...", pm)
        render_map = M.voxel_downsample(M.read_pcd_xyz(pm), args.render_voxel)
        rospy.loginfo("[simulate_replay] 渲染地图 %d 点（体素 %.2f m）",
                      len(render_map), args.render_voxel)
    rng = np.random.default_rng(args.seed)
    drift_cfg = None
    if args.drift_mode == "randomwalk":
        rd = np.random.default_rng(args.drift_seed)
        drift_cfg = {
            "fx": float(rd.uniform(0.5, 1.5)), "gx": float(rd.uniform(1.6, 2.6)),
            "fy": float(rd.uniform(0.8, 1.8)), "gy": float(rd.uniform(2.0, 3.0)),
            "fz": float(rd.uniform(0.6, 1.4)), "gz": float(rd.uniform(1.5, 2.5)),
        }
    t0_traj = frames[0][0]

    oxyz = [float(x) for x in args.offset_xyz.split(",")]
    T_offset = M.T_from_rt(M.rot_z(args.offset_yaw), oxyz)   # T_map_camera_init 真值
    exyz = [float(x) for x in args.init_err_xyz.split(",")]
    tp = [float(x) for x in args.teleport_dxyz.split(",")]

    pub_init = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1, latch=True)
    pub_scan = rospy.Publisher("/cloud_registered", PointCloud2, queue_size=2)
    pub_odom = rospy.Publisher("/aft_mapped_to_init", Odometry, queue_size=2)
    pub_gt = rospy.Publisher("/sim/ground_truth", Path, queue_size=5)

    gt_path = Path()
    gt_path.header.frame_id = "map"

    est_records = []   # [(t, x, y, yaw)]
    gt_records = []
    drift_records = []
    drift_max = [0.0, 0.0]
    teleport_time = [None]

    def on_est(msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        est_records.append((msg.header.stamp.to_sec(), p.x, p.y, p.z, _yaw_of_msg(q)))

    rospy.Subscriber("/localization/pose", PoseWithCovarianceStamped, on_est)

    # ---- 就绪握手：等地图加载完再发初始位姿/开始回放，避免丢前 16s ----
    if args.wait_ready:
        rospy.loginfo("[simulate_replay] 等待 /localization/ready ...")
        try:
            rospy.wait_for_message("/localization/ready", Bool, timeout=args.ready_timeout)
            rospy.loginfo("[simulate_replay] 定位节点已就绪")
        except rospy.ROSException:
            rospy.logwarn("[simulate_replay] 等 /localization/ready 超时（%.0fs），继续",
                          args.ready_timeout)

    # 初始位姿：从 start-at 那一帧的真值 + 注入误差（不是永远用第 0 帧）
    T0 = frames[0][1]
    T0_err = M.T_from_rt(M.rot_z(args.init_err_yaw) @ T0[:3, :3],
                         T0[:3, 3] + np.array(exyz, dtype=float))
    init_msg = PoseWithCovarianceStamped()
    init_msg.header.stamp = rospy.Time.now()
    init_msg.header.frame_id = "map"
    init_msg.pose.pose.position.x = T0_err[0, 3]
    init_msg.pose.pose.position.y = T0_err[1, 3]
    init_msg.pose.pose.position.z = T0_err[2, 3]
    init_msg.pose.pose.orientation = M.R_to_quat_msg(T0_err[:3, :3])
    pub_init.publish(init_msg)
    rospy.loginfo("[simulate_replay] 已发初始位姿（平移误差 %s m，航向误差 %.1f°），开始回放",
                  args.init_err_xyz, args.init_err_yaw)
    rospy.sleep(0.2)   # 让 latched 初始位姿先被处理

    rate = rospy.Rate(args.hz)
    teleported = False
    odom_jump = np.zeros(3)
    gt_jump = np.zeros(3)
    sent_frames = 0
    for i, (stamp, T_body_map, scan_map) in enumerate(frames):
        if rospy.is_shutdown():
            break

        if render_map is not None:
            scan_map = render_scan(
                render_map, T_body_map,
                max_range=args.render_range,
                az_res_deg=args.render_az_res,
                el_res_deg=args.render_el_res,
                noise=args.render_noise,
                dropout=args.render_dropout,
                min_el_deg=args.render_min_el,
                max_el_deg=args.render_max_el,
                rng=rng)

        # 中途注入一次"持续"跳变（不是单帧尖峰）：
        #   odom = LIO 世界系跳变：位姿和点云在 camera_init 里一起跳（物理位置不变）→
        #          测地图配准能否把 camera_init 重新锚回（推荐，物理自洽）
        #   gt   = GT+odom 一起跳、扫描不动（旧行为，物理不自洽，仅压测）
        if args.teleport_at >= 0 and i == args.teleport_at \
                and args.teleport_mode != "none" and not teleported:
            teleported = True
            teleport_time[0] = rospy.Time.now().to_sec()
            if args.teleport_mode == "gt":
                gt_jump = np.array(tp, dtype=float)
            else:
                odom_jump = np.array(tp, dtype=float)
            rospy.logwarn("[simulate_replay] 第 %d 帧注入 %s 跳变 +%.2f m（持续）",
                          i, args.teleport_mode, np.linalg.norm(tp))

        T_gt = M.T_from_rt(T_body_map[:3, :3], T_body_map[:3, 3] + gt_jump)
        T_cb = M.compose(M.t_inverse(T_offset), T_gt)        # 机体系在 camera_init
        scan_cam = M.transform_pts(M.t_inverse(T_offset), scan_map)
        if np.any(odom_jump):
            # LIO 世界系整体跳变：位姿和点云必须一起跳，才是物理自洽的
            J = M.T_from_rt(np.eye(3), odom_jump)
            T_cb = M.compose(J, T_cb)
            scan_cam = M.transform_pts(J, scan_cam)

        # 注入 LIO 世界系漂移：位姿和点云一起漂，物理位置/GT 不动。
        # 这样定位层要估的 T_map_camera_init 变成时变 T_offset·D(t)⁻¹，
        # 绿线/黄线的差就是定位层跟踪漂移的残差（不再是代数恒等）。
        dx = dy = dyaw = 0.0
        if args.drift_mode != "none":
            t_rel = max(0.0, float(stamp) - float(t0_traj))
            dx, dy, dyaw = _drift_offsets(args.drift_mode, t_rel, args.drift_xy,
                                          args.drift_yaw, args.drift_period, drift_cfg)
            D = M.T_from_rt(M.rot_z(dyaw), [dx, dy, 0.0])
            T_cb = M.compose(D, T_cb)
            scan_cam = M.transform_pts(D, scan_cam)
            drift_max[0] = max(drift_max[0], math.hypot(dx, dy))
            drift_max[1] = max(drift_max[1], abs(dyaw))
            rospy.loginfo_throttle(5.0,
                "[simulate_replay] 注入 LIO 漂移 xy=(%.2f,%.2f) yaw=%.2f°", dx, dy, dyaw)

        now = rospy.Time.now()
        drift_records.append((now.to_sec(), dx, dy, dyaw))
        od = Odometry()
        od.header.stamp = now
        od.header.frame_id = "camera_init"
        od.child_frame_id = "aft_mapped"
        od.pose.pose.position.x = T_cb[0, 3]
        od.pose.pose.position.y = T_cb[1, 3]
        od.pose.pose.position.z = T_cb[2, 3]
        od.pose.pose.orientation = M.R_to_quat_msg(T_cb[:3, :3])
        pub_odom.publish(od)

        # 补上 LIO 本该发的 camera_init -> aft_mapped，RViz 才能显示车体系/跟随视角
        ts = TransformStamped()
        ts.header.stamp = now
        ts.header.frame_id = "camera_init"
        ts.child_frame_id = "aft_mapped"
        ts.transform.translation.x = T_cb[0, 3]
        ts.transform.translation.y = T_cb[1, 3]
        ts.transform.translation.z = T_cb[2, 3]
        ts.transform.rotation = M.R_to_quat_msg(T_cb[:3, :3])
        tfb.sendTransform(ts)

        if len(scan_cam) > 0:
            pub_scan.publish(pc2.create_cloud_xyz32(
                Header(stamp=now, frame_id="camera_init"), scan_cam.astype(np.float32)))
            sent_frames += 1

        ps = PoseStamped()
        ps.header.stamp = now
        ps.header.frame_id = "map"
        ps.pose.position.x = T_gt[0, 3]
        ps.pose.position.y = T_gt[1, 3]
        ps.pose.position.z = T_gt[2, 3]
        ps.pose.orientation = M.R_to_quat_msg(T_gt[:3, :3])
        gt_path.header.stamp = now
        gt_path.poses.append(ps)
        if len(gt_path.poses) > 5000:
            gt_path.poses = gt_path.poses[-5000:]
        pub_gt.publish(gt_path)
        gt_records.append((now.to_sec(), T_gt[0, 3], T_gt[1, 3], T_gt[2, 3],
                           math.atan2(T_gt[1, 0], T_gt[0, 0])))

        rate.sleep()

    # ---- 回放结束：评测 ATE（定位输出 vs 真值）----
    rospy.loginfo("[simulate_replay] 回放结束（发布 %d 帧），等 1 秒收集定位输出...", sent_frames)
    rospy.sleep(1.0)
    if len(est_records) < 5 or not gt_records:
        rospy.logwarn("[simulate_replay] 没收到定位输出（/localization/pose），无法评测")
        return 0

    rows = []
    errs = []
    yaw_errs = []
    z_errs = []
    times = []
    for t_est, x, y, z, yaw in est_records:
        tg, gx, gy, gz, gyaw = min(gt_records, key=lambda g: abs(g[0] - t_est))
        e = float(np.hypot(x - gx, y - gy))
        ey = abs(_wrap_deg(math.degrees(yaw - gyaw)))
        ez = abs(z - gz)
        if drift_records:
            dg = min(drift_records, key=lambda d: abs(d[0] - t_est))
            ddx, ddy, ddyaw = dg[1], dg[2], dg[3]
        else:
            ddx = ddy = ddyaw = 0.0
        errs.append(e)
        yaw_errs.append(ey)
        z_errs.append(ez)
        times.append(t_est)
        rows.append((t_est, x, y, z, math.degrees(yaw), gx, gy, gz,
                     math.degrees(gyaw), e, ey, ez, ddx, ddy, ddyaw))

    st = _stats(errs)
    sy = _stats(yaw_errs)
    sz = _stats(z_errs)
    rospy.loginfo("[simulate_replay] === ATE 评测（%d 帧）===", st["n"])
    rospy.loginfo("  位置: 均值 %.2f m，中位 %.2f，RMSE %.2f，p95 %.2f，最大 %.2f",
                  st["mean"], st["median"], st["rmse"], st["p95"], st["max"])
    rospy.loginfo("  航向: 均值 %.2f°，中位 %.2f，p95 %.2f，最大 %.2f",
                  sy["mean"], sy["median"], sy["p95"], sy["max"])
    rospy.loginfo("  Z  : 均值 %.2f m，中位 %.2f，最大 %.2f（锁地面后应远小于改前）",
                  sz["mean"], sz["median"], sz["max"])
    rospy.loginfo("  前 20 帧平均 %.2f m，后 20 帧平均 %.2f m（看能否纠回来）",
                  st["first20"], st["last20"])
    if args.drift_mode != "none":
        rospy.loginfo("  注入漂移: max |xy| %.2f m, max |yaw| %.2f°（mode=%s, period=%.0fs）",
                      drift_max[0], drift_max[1], args.drift_mode, args.drift_period)
        if drift_records:
            _, dxe, dye, dyae = drift_records[-1]
            rospy.loginfo("  末帧漂移: xy=(%.2f, %.2f) yaw=%.2f° → 上面 ATE 就是跟踪残差",
                          dxe, dye, dyae)
    if teleport_time[0] is not None:
        t_tp = teleport_time[0]
        post = [(times[i], errs[i]) for i in range(len(errs)) if times[i] >= t_tp]
        settle = None
        for k in range(0, max(0, len(post) - 4)):
            if all(e < 0.5 for _, e in post[k:k + 5]):
                settle = post[k][0] - t_tp
                break
        if post:
            rospy.loginfo("  跳变后: %d 帧，最大误差 %.2f m，收敛到 <0.5m %s",
                          len(post), max(e for _, e in post),
                          ("用时 %.2fs" % settle) if settle is not None else "未收敛")
    if args.out_csv:
        with open(args.out_csv, "w") as f:
            f.write("t,est_x,est_y,est_z,est_yaw_deg,gt_x,gt_y,gt_z,gt_yaw_deg,"
                    "err_m,err_yaw_deg,err_z,drift_x,drift_y,drift_yaw_deg\n")
            for r in rows:
                f.write("%.6f,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,%.3f,"
                        "%.4f,%.3f,%.4f,%.4f,%.4f,%.3f\n" % r)
        rospy.loginfo("  逐帧误差已写入 %s", args.out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
