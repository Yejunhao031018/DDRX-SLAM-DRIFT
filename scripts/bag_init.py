#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 bag 第一帧 odom 对应的地图真值生成干净初值（+0.3m），发布 /initialpose。

用途：bag 里原 2D Pose 可能偏 6m，超出 ±5m 重定位窗口；为了测定位层本身，
用地图 lidar_poses 在 bag 起始时刻的位姿 + 小偏移作为初值。
"""
import argparse
import math
import os
import sys
import time

import rosbag
import rospy
from geometry_msgs.msg import PoseWithCovarianceStamped, Quaternion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "lidar_localization", "scripts"))
import build_scan_context as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--offset", type=float, default=0.3)
    ap.add_argument("--first", action="store_true", help="跨会话：用地图第一帧作为初值")
    args = ap.parse_args()

    bag = rosbag.Bag(args.bag)
    t0 = None
    for _topic, _msg, t in bag.read_messages(topics=["/aft_mapped_to_init"]):
        t0 = t.to_sec()
        break
    bag.close()
    if t0 is None:
        print("no /aft_mapped_to_init")
        return 1
    gt = B.parse_poses(os.path.join(args.map_dir, "lidar_poses.txt"))
    if args.first:
        ts, T, _ = gt[0]
    else:
        ts, T, _ = min(gt, key=lambda p: abs(p[0] - t0))

    rospy.init_node("bag_init", anonymous=True)
    pub = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1, latch=True)
    m = PoseWithCovarianceStamped()
    m.header.stamp = rospy.Time.now()
    m.header.frame_id = "map"
    m.pose.pose.position.x = float(T[0, 3]) + args.offset
    m.pose.pose.position.y = float(T[1, 3])
    m.pose.pose.position.z = 0.0
    yaw = math.atan2(T[1, 0], T[0, 0])
    m.pose.pose.orientation = Quaternion(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    for _ in range(20):
        pub.publish(m)
        time.sleep(0.1)   # 墙钟；use_sim_time 且 /clock 未开始时 rospy.sleep 会挂住
    print("init t=%.2f (%.2f,%.2f,yaw=%.1f)" % (ts, m.pose.pose.position.x,
          m.pose.pose.position.y, math.degrees(yaw)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
