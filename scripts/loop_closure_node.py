#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在线回环检测 + 位姿图优化（挂在 FAST-LIVO2 旁边跑的松耦合后端）。

为什么是"松耦合后端"而不是塞进 EKF：
  FAST-LIVO2 前端是迭代 EKF，状态里没有历史位姿，改它等于重写后端；业界（LIO-SAM 等）
  的通行做法就是"前端照跑 + 后端节点收位姿和点云做回环"。这个节点就是那个后端：
  不改动原算法，随时可以起停，停掉也不影响建图。

订阅:
  /aft_mapped_to_init   nav_msgs/Odometry         前端里程计（位姿）
  /cloud_registered     sensor_msgs/PointCloud2   前端配准后的世界系点云
发布:
  /loop_closure/path            nav_msgs/Path                 修正后的轨迹（rviz 里对比原轨迹）
  /loop_closure/odom            nav_msgs/Odometry             当前修正位姿
  /loop_closure/loop_markers    visualization_msgs/MarkerArray  回环连线（球=回环点，线=约束）
  /loop_closure/status          std_msgs/String               一行业务状态（便于 rostopic echo）

用法（另开终端，先起建图）:
  source ~/fast_livo2_ws/devel/setup.bash
  rosrun fast_livo loop_closure_node.py _out_dir:=$HOME/fast_livo2_ws/map/xxx
  或者直接： python3 scripts/loop_closure_node.py --out-dir map/xxx

关键参数（rosrun 时用 _名:=值，或 --参数=值）:
  kf_dist 3.0        关键帧间隔（米）
  kf_time 5.0        关键帧间隔（秒，兜底）
  kf_points 2500     每个关键帧保留的点数
  min_gap 8          回环候选的最小关键帧间隔
  search_radius 0    0=不限制（漂移大时必须 0，只靠描述子）
  sc_thresh 0.10     Scan Context 距离阈值（归一化）
  icp_max_corr 0.35  ICP 关联距离 (m)
  icp_min_inlier 0.5 ICP 内点率下限
  icp_max_rmse 0.35  ICP RMSE 上限 (m)
  pgo_min_loops 1    累计多少条回环后触发一次位姿图优化
"""
import math
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_closure import (  # noqa: E402
    icp, scan_context, sc_distance, edge_residual, optimize_pose_graph,
    se3_mul, se3_inv, se3_exp, so3_exp, quat_to_rot, rot_to_quat,
)

try:
    import rospy
    from nav_msgs.msg import Odometry, Path as RosPath
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseStamped, Point
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError:
    print("!! 需要 ROS 环境（先 source /opt/ros/noetic/setup.bash）", file=sys.stderr)
    raise


from loop_closure import so3_log as so3_log_np  # noqa: E402


# ============================================================================
# PointCloud2 -> numpy（不依赖 ros_numpy，直接按字段偏移解析）
# ============================================================================
def cloud_to_xyz(msg):
    fields = {f.name: (f.offset, f.datatype) for f in msg.fields}
    if not all(k in fields for k in ("x", "y", "z")):
        return np.zeros((0, 3))
    step = msg.point_step
    n = msg.width * msg.height
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < step * n:
        return np.zeros((0, 3))
    buf = buf[:step * n].reshape(n, step)
    out = np.empty((n, 3), dtype=np.float64)
    for i, k in enumerate(("x", "y", "z")):
        off, dt = fields[k]
        if dt != PointField.FLOAT32:
            return np.zeros((0, 3))
        out[:, i] = buf[:, off:off + 4].copy().view(np.float32)[:, 0]
    return out[np.isfinite(out).all(axis=1)]


# ============================================================================
# 主节点
# ============================================================================
class LoopClosureNode:
    def __init__(self):
        self.kf_dist = float(rospy.get_param("~kf_dist", 3.0))
        self.kf_time = float(rospy.get_param("~kf_time", 5.0))
        self.kf_points = int(rospy.get_param("~kf_points", 2500))
        self.min_gap = int(rospy.get_param("~min_gap", 8))
        self.search_radius = float(rospy.get_param("~search_radius", 0.0))
        self.sc_thresh = float(rospy.get_param("~sc_thresh", 0.10))
        self.icp_max_corr = float(rospy.get_param("~icp_max_corr", 0.35))
        self.icp_min_inlier = float(rospy.get_param("~icp_min_inlier", 0.65))
        self.icp_max_rmse = float(rospy.get_param("~icp_max_rmse", 0.20))
        self.max_range = float(rospy.get_param("~max_range", 40.0))
        self.pgo_min_loops = int(rospy.get_param("~pgo_min_loops", 1))
        # 序列一致性校验：真回环在"下一帧"上也应对得上（抑制沿墙滑动造成的假回环）
        self.seq_check = int(rospy.get_param("~seq_check", 1))
        self.seq_tol_t = float(rospy.get_param("~seq_tol_t", 1.0))
        self.seq_tol_r = float(rospy.get_param("~seq_tol_r", 0.18))
        self.pending = None
        self.queue = queue.Queue(maxsize=200)
        self.max_kf = int(rospy.get_param("~max_kf", 400))
        out_dir = rospy.get_param("~out_dir", "")
        self.out_dir = os.path.abspath(out_dir) if out_dir else ""
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)

        self.lock = threading.Lock()
        self.odom = None                  # (R, t)
        self.last_kf_time = 0.0
        self.kfs = []                     # {R,t,body,sc}
        self.poses_opt = []               # 优化后的位姿（与 kfs 对齐）
        self.loops = []                   # (i, j, Rz, tz)
        self.n_loops_used = 0
        self.pgo_running = False
        self.pgo_count = 0

        self.pub_path = rospy.Publisher("/loop_closure/path", RosPath, queue_size=1)
        self.pub_odom = rospy.Publisher("/loop_closure/odom", Odometry, queue_size=10)
        self.pub_mark = rospy.Publisher("/loop_closure/loop_markers", MarkerArray,
                                        queue_size=1)
        self.pub_status = rospy.Publisher("/loop_closure/status", String, queue_size=5)
        rospy.Subscriber("/aft_mapped_to_init", Odometry, self.cb_odom, queue_size=50)
        rospy.Subscriber("/cloud_registered", PointCloud2, self.cb_cloud, queue_size=5)

        threading.Thread(target=self._worker, daemon=True).start()
        rospy.loginfo("[LC] ready. kf_dist=%.1fm kf_time=%.1fs min_gap=%d sc_thresh=%.2f "
                      "out_dir=%s", self.kf_dist, self.kf_time, self.min_gap,
                      self.sc_thresh, self.out_dir or "(none)")
        self._status(0, 0, 0.0)

    # ---------------- 回调 ----------------
    def cb_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        with self.lock:
            self.odom = (quat_to_rot([q.x, q.y, q.z, q.w]), np.array([p.x, p.y, p.z]))

    def cb_cloud(self, msg):
        if self.odom is None:
            return
        pts = cloud_to_xyz(msg)
        if len(pts) < 200:
            return
        with self.lock:
            odom = (self.odom[0].copy(), self.odom[1].copy())
            need = (not self.kfs) or self._need_keyframe(odom)
        if not need:
            return
        R, t = odom
        body = (pts - t) @ R                      # 世界系 -> 机体系
        if len(body) > self.kf_points:
            sel = np.random.default_rng(len(self.kfs)).choice(
                len(body), self.kf_points, replace=False)
            body = body[np.sort(sel)]
        sc = scan_context(body, max_r=self.max_range)
        kf = {"R": R, "t": t, "body": body, "sc": sc}
        idx = len(self.kfs)
        with self.lock:
            self.kfs.append(kf)
            self.poses_opt.append((R, t))
            self.last_kf_time = time.time()
        rospy.loginfo("[LC] keyframe %d  t=(%.1f, %.1f, %.1f)  %d pts",
                      idx, t[0], t[1], t[2], len(body))
        try:
            self.queue.put_nowait(idx)
        except queue.Full:
            rospy.logwarn("[LC] 队列已满，丢弃关键帧 %d 的检测", idx)

    # ---------------- 工作线程：串行处理关键帧（避免多线程抢 CPU、顺序错乱） ----------------
    def _worker(self):
        while not rospy.is_shutdown():
            try:
                idx = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._detect_and_optimize(idx)
            except Exception:
                rospy.logerr("[LC] 处理关键帧 %d 异常:\n%s", idx, traceback.format_exc())

    # ---------------- 关键帧选取 ----------------
    def _need_keyframe(self, odom):
        if not self.kfs:
            return True
        last = self.kfs[-1]
        if np.linalg.norm(odom[1][:2] - last["t"][:2]) > self.kf_dist:
            return True
        return (time.time() - self.last_kf_time) > self.kf_time

    # ---------------- 回环 + 优化（在线程里跑） ----------------
    def _seq_verify(self, idx):
        """用"上一帧的候选 + 这一帧"做一致性复核；通过则返回 (j, T)。"""
        pend = self.pending
        self.pending = None
        self.queue = queue.Queue(maxsize=200)
        if not pend or not self.seq_check:
            return None
        if pend["i"] != idx - 1:
            return None
        j2 = pend["j"] + 1
        if j2 >= idx - 1:
            return None
        T0 = pend["T"]
        T2, rmse2, inl2 = icp(self.kfs[idx]["body"], self.kfs[j2]["body"], T0,
                              max_corr=self.icp_max_corr)
        dt = float(np.linalg.norm(T2[:3, 3] - T0[:3, 3]))
        dR = float(np.linalg.norm(so3_log_np(T2[:3, :3].T @ T0[:3, :3])))
        ok = (inl2 >= self.icp_min_inlier * 0.8 and dt < self.seq_tol_t
              and dR < self.seq_tol_r)
        rospy.loginfo("[LC] 序列复核 %d<->%d: inlier=%.2f dt=%.2fm dR=%.1f°  %s",
                      idx, j2, inl2, dt, math.degrees(dR), "OK" if ok else "reject")
        if ok:
            return (pend["j"], pend["T"])
        return None

    def _detect_and_optimize(self, idx):
        # ① 先复核上一个候选（顺序：候选 -> 下一帧确认）
        with self.lock:
            if idx != len(self.kfs) - 1:
                return
            kf = self.kfs[idx]
            history = list(range(max(0, idx - self.max_kf), idx))
            scs = np.array([self.kfs[j]["sc"] for j in history]) if history else None
            ts = [self.kfs[j]["t"] for j in history]
        if scs is None or len(history) == 0:
            return

        best = None
        for n, j in enumerate(history):
            if idx - j < self.min_gap:
                continue
            if self.search_radius > 0 and np.linalg.norm(kf["t"] - ts[n]) > self.search_radius:
                continue
            d, shift = sc_distance(kf["sc"], scs[n])
            if d > self.sc_thresh:
                continue
            if best is None or d < best[0]:
                best = (d, shift, j)
        if best is None:
            return

        d, shift, j = best
        other = self.kfs[j]
        Rz0, tz0 = se3_mul(*se3_inv(other["R"], other["t"]), kf["R"], kf["t"])
        yaw = 2 * math.pi * shift / kf["sc"].shape[1]
        Ryaw, _ = se3_exp(np.array([0, 0, 0, 0, 0, yaw]))
        best_icp = None
        for T0 in (np.array([[Rz0[0, 0], Rz0[0, 1], Rz0[0, 2], tz0[0]],
                             [Rz0[1, 0], Rz0[1, 1], Rz0[1, 2], tz0[1]],
                             [Rz0[2, 0], Rz0[2, 1], Rz0[2, 2], tz0[2]],
                             [0, 0, 0, 1.0]]),
                   np.block([[Ryaw, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])):
            T, rmse, inl = icp(kf["body"], other["body"], T0, max_corr=self.icp_max_corr)
            if best_icp is None or (inl, -rmse) > (best_icp[2], -best_icp[1]):
                best_icp = (T, rmse, inl)
        T, rmse, inl = best_icp
        ok = (inl >= self.icp_min_inlier) and (rmse <= self.icp_max_rmse)
        rospy.loginfo("[LC] candidate %d<->%d  SC=%.3f  ICP rmse=%.3f inlier=%.2f  %s",
                      idx, j, d, rmse, inl, "OK" if ok else "reject")
        if not ok:
            return

        if self.seq_check:
            # 序列一致性：真回环在"上一对关键帧 (i-1, j-1)"上也能对齐，且相对位姿接近。
            # 沿墙滑动造成的假回环在这一步会被打掉。
            if idx - 1 <= 0 or j - 1 < 0:
                return
            with self.lock:
                a, b = self.kfs[idx - 1]["body"], self.kfs[j - 1]["body"]
            T2, rmse2, inl2 = icp(a, b, T, max_corr=self.icp_max_corr)
            dt = float(np.linalg.norm(T2[:3, 3] - T[:3, 3]))
            dR = float(np.linalg.norm(so3_log_np(T2[:3, :3].T @ T[:3, :3])))
            if not (inl2 >= self.icp_min_inlier * 0.8 and dt < self.seq_tol_t
                    and dR < self.seq_tol_r):
                rospy.loginfo("[LC] 序列校验未过 %d<->%d: inlier=%.2f dt=%.2fm dR=%.1f°",
                              idx, j, inl2, dt, math.degrees(dR))
                return
            rospy.loginfo("[LC] 序列校验通过 %d<->%d (dt=%.2fm dR=%.1f°)",
                          idx, j, dt, math.degrees(dR))

        with self.lock:
            self.loops.append((j, idx, T[:3, :3], T[:3, 3]))
            need_pgo = (len(self.loops) - self.n_loops_used) >= self.pgo_min_loops
            if not need_pgo or self.pgo_running:
                return
            self.pgo_running = True
            n_loops = len(self.loops)
            kfs_snapshot = [dict(R=k["R"], t=k["t"]) for k in self.kfs]
        try:
            self._run_pgo(kfs_snapshot, list(self.loops), n_loops)
        finally:
            with self.lock:
                self.pgo_running = False

    def _run_pgo(self, kfs_snapshot, loops, n_loops):
        poses = [(k["R"], k["t"]) for k in kfs_snapshot]
        edges = []
        for i in range(len(poses) - 1):
            Rz, tz = se3_mul(*se3_inv(poses[i][0], poses[i][1]),
                             poses[i + 1][0], poses[i + 1][1])
            edges.append((i, i + 1, Rz, tz, 1.0, 10.0))
        for (i, j, Rz, tz) in loops:
            edges.append((i, j, Rz, tz, 1.0, 1.0))
        t0 = time.time()
        new, cost = optimize_pose_graph(poses, edges, iters=40, verbose=False)

        # 一轮离群回环剔除：优化后残差明显偏大的回环大概率是假回环，
        # 丢掉后重优化（等价于鲁棒核的硬阈值版本）
        def loop_res(p, i, j, Rz, tz):
            return float(np.linalg.norm(edge_residual(p[i][0], p[i][1], p[j][0], p[j][1], Rz, tz)))
        res = np.array([loop_res(new, i, j, Rz, tz) for (i, j, Rz, tz) in loops])
        if len(res) >= 4:
            thr = max(1.0, 3.0 * float(np.median(res)))
            keep = [e for e, r in zip(loops, res) if r <= thr]
            if 0 < len(keep) < len(loops):
                rospy.loginfo("[LC] 剔除离群回环 %d 条（阈值 %.2f，中位 %.2f）",
                              len(loops) - len(keep), thr, float(np.median(res)))
                edges2 = edges[:len(poses) - 1] + [(i, j, Rz, tz, 1.0, 1.0)
                                                   for (i, j, Rz, tz) in keep]
                new, cost = optimize_pose_graph(poses, edges2, iters=60, verbose=False)
        with self.lock:
            self.poses_opt = list(new)
            self.n_loops_used = n_loops
            self.pgo_count += 1
        e_old = np.linalg.norm(poses[-1][1] - poses[0][1])
        e_new = np.linalg.norm(new[-1][1] - new[0][1])
        rospy.loginfo("[LC] PGO #%d: %d kf, %d loops, %.2fs, 首末差 %.2f m -> %.2f m",
                      self.pgo_count, len(poses), len(loops), time.time() - t0, e_old, e_new)
        self._status(len(self.kfs), len(loops), e_new)
        self._publish()
        if self.out_dir:
            try:
                with open(os.path.join(self.out_dir, "loop_closure_online.txt"), "w") as f:
                    f.write("# PGO #%d  keyframes=%d loops=%d 首末差 %.3f -> %.3f m\n"
                            % (self.pgo_count, len(poses), len(loops), e_old, e_new))
                    for k, ((Ro, to), (R, t)) in enumerate(zip(poses, new)):
                        q = rot_to_quat(R)
                        qo = rot_to_quat(Ro)
                        # k  ox oy oz oqx oqy oqz oqw   nx ny nz nqx nqy nqz nqw
                        f.write("%d %.6f %.6f %.6f %.6f %.6f %.6f %.6f "
                                "%.6f %.6f %.6f %.6f %.6f %.6f %.6f\n"
                                % (k, to[0], to[1], to[2], qo[0], qo[1], qo[2], qo[3],
                                   t[0], t[1], t[2], q[0], q[1], q[2], q[3]))
                    f.write("# loops (i j):\n")
                    for (i, j, _, _) in loops:
                        f.write("# %d %d\n" % (i, j))
            except Exception as e:
                rospy.logwarn("[LC] 写结果失败: %s", e)

    # ---------------- 发布 ----------------
    def _status(self, n_kf, n_loops, loop_err):
        m = String()
        m.data = "keyframes=%d loops=%d pgo=%d 首末差=%.2fm" % (
            n_kf, n_loops, self.pgo_count, loop_err)
        self.pub_status.publish(m)

    def _publish(self):
        with self.lock:
            poses = list(self.poses_opt)
            loops = list(self.loops)
            kfs = list(self.kfs)
        if not poses:
            return
        path = RosPath()
        path.header.frame_id = "camera_init"
        path.header.stamp = rospy.Time.now()
        for (R, t) in poses:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = t
            q = rot_to_quat(R)
            ps.pose.orientation.x, ps.pose.orientation.y = q[0], q[1]
            ps.pose.orientation.z, ps.pose.orientation.w = q[2], q[3]
            path.poses.append(ps)
        self.pub_path.publish(path)

        od = Odometry()
        od.header = path.header
        R, t = poses[-1]
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = t
        q = rot_to_quat(R)
        od.pose.pose.orientation.x, od.pose.pose.orientation.y = q[0], q[1]
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = q[2], q[3]
        self.pub_odom.publish(od)

        arr = MarkerArray()
        n_pose = len(poses)
        for k, (i, j, _, _) in enumerate(loops):
            if i >= n_pose or j >= n_pose:      # 快照之后新加的回环，等下次一起画
                continue
            mk = Marker()
            mk.header = path.header
            mk.ns = "loops"
            mk.id = k
            mk.type = Marker.LINE_STRIP
            mk.action = Marker.ADD
            mk.scale.x = 0.4
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.1, 1.0, 0.3, 0.9
            for node in (i, j):
                p = poses[node][1]
                mk.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
            arr.markers.append(mk)
        self.pub_mark.publish(arr)


def main():
    rospy.init_node("loop_closure", anonymous=False)
    LoopClosureNode()
    rospy.spin()


if __name__ == "__main__":
    main()
