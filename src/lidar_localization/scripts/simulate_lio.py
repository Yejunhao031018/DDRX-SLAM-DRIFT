#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仿真 LIO：没有真雷达时，从先验地图里生成一条虚拟轨迹 + 虚拟扫描，喂给定位节点。

它扮演"FAST-LIVO2 建图那套"的角色，发布和真 LIO 完全一样的话题：
  /initialpose          起始位姿（带一点偏差，模拟 RViz 2D Pose 的粗估计）
  /cloud_registered     虚拟实时扫描（camera_init 系）
  /aft_mapped_to_init   虚拟 LIO 里程（camera_init -> aft_mapped）
  /sim/ground_truth     真值轨迹（map 系，用于对比/评测）

关键点：给 camera_init 与 map 之间加了一个固定偏移 T_offset，定位节点必须靠 ICP
真的估计出这个偏移。为避开点云 ICP 在周期自相似结构上的平移歧义，启动时会自动
搜索一个"单帧 ICP 能收敛"的圆心，保证演示能跑通。

用法（配合 launch，见 sim_localization.launch）：
  roslaunch lidar_localization sim_localization.launch prior_map:=<绝对路径>
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_localizer as M
from scipy.spatial import cKDTree


def extract_scan(map_pts, T_body_map, range_max=30.0, n=2000, seed=None):
    """提取"机体系在 T_body_map（map 系）时看到的点"：30 m 内全视角球 + 随机子采样。
    返回 scan 点（map 系）。"""
    p = map_pts[np.linalg.norm(map_pts - T_body_map[:3, 3], axis=1) < range_max]
    if len(p) > n:
        rng = np.random.default_rng(seed)
        p = p[rng.choice(len(p), n, replace=False)]
    return p


def make_circle_traj(center, radius, n, yaw0=0.0):
    """在 center 高度上生成一个水平圆轨迹，朝向沿切线。返回 T_map_body 列表。"""
    traj = []
    for i in range(n):
        a = yaw0 + 2.0 * math.pi * i / n
        pos = center + np.array([radius * math.cos(a), radius * math.sin(a), 0.0])
        R = M.rot_z(math.degrees(a) + 90.0)   # 切线朝向
        traj.append(M.T_from_rt(R, pos))
    return traj


def find_good_center(map_pts, tree, map_normals, T_offset, init_err, n_try=40):
    """搜一个"单帧 ICP 能收敛"的圆心，避开周期自相似导致平移锁错的位置。"""
    for seed in range(n_try):
        rng = np.random.default_rng(seed)
        vp = map_pts[int(rng.choice(len(map_pts)))]
        T_body_map = M.T_from_rt(M.rot_z(0.0), vp)
        scan = extract_scan(map_pts, T_body_map, 30.0, 2000, seed)
        scan_cam = M.transform_pts(M.t_inverse(T_offset), scan)
        T_cb = M.compose(M.t_inverse(T_offset), T_body_map)
        init = M.compose(M.T_from_rt(np.eye(3), [init_err, 0, 0]),
                         M.compose(T_body_map, M.t_inverse(T_cb)))
        T_est, inl, rms = M.multiscale_align(scan_cam, map_pts, map_normals, tree, init,
                                             yaw_search=(5.0, 35.0))
        et, er = M._report(T_est, T_offset)
        if et < 0.3 and er < 3.0:
            return vp, seed
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="", help="先验地图 PCD（绝对路径，必填）")
    ap.add_argument("--range", type=float, default=30.0)
    ap.add_argument("--radius", type=float, default=3.0)
    ap.add_argument("--n-pose", type=int, default=60)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--offset-yaw", type=float, default=5.0)
    ap.add_argument("--offset-xyz", default="0.3,0.2,0.0")
    ap.add_argument("--init-err", type=float, default=0.3)
    args, _ = ap.parse_known_args()

    import rospy
    import sensor_msgs.point_cloud2 as pc2
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header

    rospy.init_node("simulate_lio")
    map_path = args.map
    if not map_path or not os.path.exists(map_path):
        rospy.logerr("[simulate_lio] 缺先验地图 --map=%s", map_path)
        return 1

    rospy.loginfo("[simulate_lio] 加载地图 %s ...", map_path)
    raw = M.read_pcd_xyz(map_path)
    map_pts = M.voxel_downsample(raw, 0.25)
    rospy.loginfo("[simulate_lio] 地图 %d -> %d 点，建 KD-tree + 法向 ...", len(raw), len(map_pts))
    tree = cKDTree(map_pts)
    map_normals = M.estimate_normals(map_pts, k=10)

    oxyz = [float(x) for x in args.offset_xyz.split(",")]
    T_offset = M.T_from_rt(M.rot_z(args.offset_yaw), oxyz)   # T_map_camera_init 真值

    rospy.loginfo("[simulate_lio] 搜索能收敛的圆心（最多 40 个候选）...")
    center, cseed = find_good_center(map_pts, tree, map_normals, T_offset, args.init_err)
    if center is None:
        center = map_pts[int(np.argmin(np.linalg.norm(map_pts - map_pts.mean(0), axis=1)))]
        rospy.logwarn("[simulate_lio] 没找到收敛圆心，退到质心 %s", np.round(center, 2))
    else:
        rospy.loginfo("[simulate_lio] 收敛圆心(seed=%d) %s，半径 %.1f m，%d 帧 @ %.1f Hz",
                      cseed, np.round(center, 2), args.radius, args.n_pose, args.hz)

    traj = make_circle_traj(center, args.radius, args.n_pose)

    pub_init = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1, latch=True)
    pub_scan = rospy.Publisher("/cloud_registered", PointCloud2, queue_size=2)
    pub_odom = rospy.Publisher("/aft_mapped_to_init", Odometry, queue_size=2)
    pub_gt = rospy.Publisher("/sim/ground_truth", Path, queue_size=5)

    gt_path = Path()
    gt_path.header.frame_id = "map"

    def pub_pose_and_scan(i):
        T_body_map = traj[i % len(traj)]                        # 机体系在 map 真值
        T_cb = M.compose(M.t_inverse(T_offset), T_body_map)     # 机体系在 camera_init
        scan_map = extract_scan(map_pts, T_body_map, args.range)
        scan_cam = M.transform_pts(M.t_inverse(T_offset), scan_map)

        now = rospy.Time.now()
        od = Odometry()
        od.header.stamp = now
        od.header.frame_id = "camera_init"
        od.child_frame_id = "aft_mapped"
        od.pose.pose.position.x = T_cb[0, 3]
        od.pose.pose.position.y = T_cb[1, 3]
        od.pose.pose.position.z = T_cb[2, 3]
        od.pose.pose.orientation = M.R_to_quat_msg(T_cb[:3, :3])
        pub_odom.publish(od)

        if len(scan_cam) > 0:
            pub_scan.publish(pc2.create_cloud_xyz32(
                Header(stamp=now, frame_id="camera_init"), scan_cam.astype(np.float32)))

        ps = PoseStamped()
        ps.header.stamp = now
        ps.header.frame_id = "map"
        ps.pose.position.x = T_body_map[0, 3]
        ps.pose.position.y = T_body_map[1, 3]
        ps.pose.position.z = T_body_map[2, 3]
        ps.pose.orientation = M.R_to_quat_msg(T_body_map[:3, :3])
        gt_path.header.stamp = now
        gt_path.poses.append(ps)
        pub_gt.publish(gt_path)

    # 初始位姿：真值起点 + 一点平移误差（模拟 RViz 2D Pose 的粗估计）
    T0 = traj[0]
    T0_err = M.T_from_rt(T0[:3, :3], [T0[0, 3] + args.init_err, T0[1, 3], T0[2, 3]])
    init_msg = PoseWithCovarianceStamped()
    init_msg.header.stamp = rospy.Time.now()
    init_msg.header.frame_id = "map"
    init_msg.pose.pose.position.x = T0_err[0, 3]
    init_msg.pose.pose.position.y = T0_err[1, 3]
    init_msg.pose.pose.position.z = T0_err[2, 3]
    init_msg.pose.pose.orientation = M.R_to_quat_msg(T0_err[:3, :3])
    pub_init.publish(init_msg)
    rospy.loginfo("[simulate_lio] 已发初始位姿（注入 %.2f m 平移误差），开始循环", args.init_err)

    rate = rospy.Rate(args.hz)
    i = 0
    while not rospy.is_shutdown():
        pub_pose_and_scan(i)
        i += 1
        rate.sleep()


if __name__ == "__main__":
    main()
