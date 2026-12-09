#!/usr/bin/env python3
"""A1：真实轨迹上的「延迟 → 陈旧先验 → 位移」量化，以及匀速外推（CV）能消掉多少。

为什么先做这个（不跑配准）：
  1) 论文的动机是 d ≈ v·δ。这个关系必须用【真实轨迹】验证，而不是拿 v·δ 当公理。
  2) 审稿人必问：既然有里程计，为什么不直接按速度外推？
     答案必须是量化过的，不能是口号。
  3) 位移到底有没有出盆地（中位 ~1 m），决定"延迟是不是真问题"。

三个先验，全部只用【因果】信息（t-δ 及以前）：

  STALE   ：直接把 t-δ 的位姿当先验（无外推的纯匹配系统）
  CV      ：从 t-δ 的位姿按 中心差分速度/角速度 外推 δ（最常见的补救）
  ORACLE  ：真值位姿（上界，用来量 CV 的残余）

速度与角速度一律【相邻帧中心差分】，禁止样条求导（会平滑掉尖峰）。
判据：先验平移误差 |t_pred - t_true|；分别报 3D 与 xy；按速度分层。
对照盆地：a4 的每帧 50% 恢复半径 ρ（along/lat），判断"残余是否在盆内"。

输出 a1_extrap.json。
"""
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

MAP_DIR = "map/loc_robust_1123_222906"
OUT = "experiments/a1/a1_extrap.json"
DELTAS = [0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts = r[:, 0] - r[0, 0]
tv = r[:, 1:4]
Rq = Rot.from_quat(r[:, 4:8])
n = len(ts)
print("lidar_poses: %d frames, %.1f s, dt med %.4f" % (n, ts[-1], np.median(np.diff(ts))))

# ---- 相邻帧中心差分（下标 i 的速度用 i-1,i+1）----
dt = np.diff(ts)
dR = Rq[:-1].inv() * Rq[1:]                    # body-frame 相对旋转
rv_rel = dR.as_rotvec()                         # (n-1, 3) 机体系增量旋转
# 机体系角速度（相邻帧增量 / dt 的中心差分平均）。
# dR = R_{i-1}^T R_i 是机体系相对旋转，其 rotvec/dt 就是机体系角速度。
w_body = np.zeros((n, 3))
for i in range(1, n - 1):
    w_body[i] = 0.5 * (rv_rel[i - 1] / dt[i - 1] + rv_rel[i] / dt[i])
w_body[0] = rv_rel[0] / dt[0]
w_body[-1] = rv_rel[-1] / dt[-1]

# 世界系线速度（中心差分）
v_c = np.zeros((n, 3))
v_c[1:-1] = (tv[2:] - tv[:-2]) / (ts[2:] - ts[:-2])[:, None]
v_c[0] = (tv[1] - tv[0]) / dt[0]
v_c[-1] = (tv[-1] - tv[-2]) / dt[-1]

sp = np.linalg.norm(v_c[:, :2], axis=1)
om = np.abs(w_body[:, 2])                       # yaw rate（3-DOF 定位只关心 z 轴转动）


def T_at(i):
    T = np.eye(4)
    T[:3, :3] = Rq[i].as_matrix()
    T[:3, 3] = tv[i]
    return T


def T_at_time(t):
    """连续位姿：相邻帧线性平移 + slerp 旋转。

    只对【位姿】插值；速度/角速度仍用相邻帧中心差分（禁止样条求导）。
    """
    if t <= ts[0]:
        return T_at(0)
    if t >= ts[-1]:
        return T_at(n - 1)
    i = int(np.searchsorted(ts, t, side="right") - 1)
    i = min(i, n - 2)
    a = (t - ts[i]) / (ts[i + 1] - ts[i])
    T = np.eye(4)
    T[:3, 3] = (1 - a) * tv[i] + a * tv[i + 1]
    q = Rq[i] * Rot.from_rotvec(a * (Rq[i].inv() * Rq[i + 1]).as_rotvec())
    T[:3, :3] = q.as_matrix()
    return T


def vel_at_time(t):
    """t 处线速度/角速度：用包围 t 的相邻原始帧中心差分。"""
    i = int(np.clip(np.searchsorted(ts, t), 1, n - 2))
    return v_c[i], w_body[i]


def vel_causal(t):
    """【因果】速度：只用 t 及以前的帧（后向差分），模拟"此刻能拿到的历史速度"。

    这是公平基线的关键：如果 CV 用中心差分，δ 恰好一个帧周期时模板会摸到 t_k
    本身（正在估计的那一帧），等于偷看答案。物理统计里可以用中心差分，但作为
    "预测器"必须只用过去。
    """
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 1, n - 1))
    v = (tv[i] - tv[i - 1]) / (ts[i] - ts[i - 1])
    wb = rv_rel[i - 1] / dt[i - 1]          # 机体系增量 / dt（区间 i-1→i）
    return v, wb


def extrapolate_dt(T0, v, wb, delta):
    """从位姿 T0（时刻 t-δ）按 v（世界系）、wb（机体系）外推 delta。"""
    T = T0.copy()
    T[:3, 3] = T0[:3, 3] + v * delta
    T[:3, :3] = T0[:3, :3] @ Rot.from_rotvec(wb * delta).as_matrix()
    return T


# ---- 合理性掩码 ----
# 部署是 3-DOF（只用 xy/yaw），所以主掩码看 xy/yaw 合理性，不看 z：
#   * LIO z 在 tk>120 后发散到 -298 m，但 xy 仍连续（步长 ≤3.18 m，与 28 m/s@10Hz 一致）；
#   * roll/pitch 全程 ≤25°，未崩。
# 另给"严格版"（|z|≤5）用于对照：严格版会把高速段全删掉（高速段 z 全发散），
# 那样 A1 就只能在 4–6 m/s 上证，与论文"高速"的定位不符。
eul = Rq.as_euler("ZYX", degrees=True)
rp = np.maximum(np.abs(eul[:, 1]), np.abs(eul[:, 2]))
step_xy = np.zeros(n)
step_xy[1:] = np.linalg.norm(np.diff(tv[:, :2], axis=0), axis=1)   # 相邻帧 xy 位移
good = (rp <= 25.0) & (step_xy <= 4.5)          # xy 主口径（4.5 m/帧 ≈ 45 m/s，高于实测 29）
good_strict = good & (np.abs(tv[:, 2]) <= 5.0)   # 严格版（对照）
print("good(xy): %d/%d (%.0f%%)  |  strict(|z|<=5): %d/%d (%.0f%%)"
      % (good.sum(), n, 100 * good.mean(), good_strict.sum(), n, 100 * good_strict.mean()))
print("  xy 速度(good) p50 %.1f p90 %.1f p99 %.1f max %.1f"
      % tuple(list(np.percentile(np.linalg.norm(v_c[good][:, :2], axis=1), [50, 90, 99])) +
              [float(np.linalg.norm(v_c[good][:, :2], axis=1).max())]))

# 逐帧 × 逐 δ
rows = []
for i in range(1, n):
    if not good[i]:
        continue
    for d in DELTAS:
        tgt = ts[i] - d
        if tgt < ts[1]:
            continue
        ig = int(np.clip(np.searchsorted(ts, tgt), 1, n - 2))
        if not good[ig]:
            continue
        Ttrue = T_at(i)
        Tstale = T_at_time(tgt)
        v, wb = vel_causal(tgt)
        Tcv = extrapolate_dt(Tstale, v, wb, d)

        # 误差必须是【传感器本体系】的相对位姿误差 T_pred^{-1} T_true：
        #   * 平移 = 传感器自身位移 |t_pred - t_true|（这才是"扫描被挪了多远"）；
        #   * 转角 = 相对旋转角。
        # 绝不能用 T_pred T_true^{-1} 的平移分量：位姿离世界原点 250 m 时，
        # 1° 姿态误差会经杠杆臂变成 4 m 的假"位移"（本轮实测踩过这个坑，
        # 8-12 m/s 档曾算出 20 m 的荒谬值）。
        def rel_err(Tp, Tt):
            Tr = np.linalg.inv(Tp) @ Tt
            e_xy = float(np.linalg.norm(Tr[:2, 3]))
            e_3d = float(np.linalg.norm(Tr[:3, 3]))
            ang = float(np.degrees(np.linalg.norm(Rot.from_matrix(Tr[:3, :3]).as_rotvec())))
            return e_xy, e_3d, ang

        es_xy, es_3d, es_ang = rel_err(Tstale, Ttrue)
        ec_xy, ec_3d, ec_ang = rel_err(Tcv, Ttrue)
        rows.append(dict(i=int(i), tk=float(ts[i]), d_req=float(d),
                         v=float(np.linalg.norm(v[:2])), om=float(np.abs(wb[2])),
                         e_stale=es_3d, e_cv=ec_3d,
                         e_stale_xy=es_xy, e_cv_xy=ec_xy,
                         e_stale_ang=es_ang, e_cv_ang=ec_ang,
                         e_stale_z=float(abs((np.linalg.inv(Tstale) @ Ttrue)[2, 3])),
                         e_cv_z=float(abs((np.linalg.inv(Tcv) @ Ttrue)[2, 3])),
                         res_stale_xy=[float((np.linalg.inv(Tstale) @ Ttrue)[0, 3]),
                                       float((np.linalg.inv(Tstale) @ Ttrue)[1, 3])],
                         res_cv_xy=[float((np.linalg.inv(Tcv) @ Ttrue)[0, 3]),
                                    float((np.linalg.inv(Tcv) @ Ttrue)[1, 3])],
                         yaw=float(Rq[i].as_euler("ZYX", degrees=False)[0]),
                         x=float(tv[i, 0]), y=float(tv[i, 1]),
                         vd=float(np.linalg.norm(v[:2]) * d),
                         wd=float(np.degrees(abs(wb[2])) * d)))

print("样本 %d" % len(rows), flush=True)

# ---- 汇总：按 δ 分层 ----
summary = {}
for d in DELTAS:
    rr = [x for x in rows if abs(x["d_req"] - d) < 1e-9]
    if not rr:
        continue

    def st(key):
        a = np.array([x[key] for x in rr])
        return dict(p50=float(np.median(a)), p90=float(np.percentile(a, 90)),
                    p99=float(np.percentile(a, 99)), max=float(a.max()),
                    frac05=float((a > 0.5).mean()), frac10=float((a > 1.0).mean()))

    summary["%g" % d] = dict(n=len(rr), d_real=float(d),
                            vd_p50=float(np.median([x["vd"] for x in rr])),
                            vd_p90=float(np.percentile([x["vd"] for x in rr], 90)),
                            wd_p90=float(np.percentile([x["wd"] for x in rr], 90)),
                            stale=st("e_stale"), cv=st("e_cv"),
                            stale_xy=st("e_stale_xy"), cv_xy=st("e_cv_xy"),
                            stale_ang=st("e_stale_ang"), cv_ang=st("e_cv_ang"),
                            stale_z=st("e_stale_z"), cv_z=st("e_cv_z"))
    s = summary["%g" % d]
    print("\nδ=%3.0f ms | stale 3D p50 %.3f p90 %.3f | CV 3D p50 %.3f p90 %.3f p99 %.3f | "
          "stale>0.5 %.0f%% CV>0.5 %.0f%% | CV>1m %.1f%% | z: stale p50 %.3f CV p50 %.3f"
          % (d * 1000, s["stale"]["p50"], s["stale"]["p90"],
             s["cv"]["p50"], s["cv"]["p90"], s["cv"]["p99"],
             100 * s["stale"]["frac05"], 100 * s["cv"]["frac05"], 100 * s["cv"]["frac10"],
             s["stale_z"]["p50"], s["cv_z"]["p50"]))

# ---- 按速度分层（δ=100 ms 与 200 ms，论文主用点）----
speed_bands = [(0, 1), (1, 4), (4, 6), (6, 8), (8, 12), (12, 40)]
byst = {}
for d in (0.10, 0.20):
    rr = [x for x in rows if abs(x["d_req"] - d) < 1e-9]
    bands = {}
    for lo, hi in speed_bands:
        b = [x for x in rr if lo <= x["v"] < hi]
        if len(b) < 5:
            continue
        bands["%d-%d" % (lo, hi)] = dict(
            n=len(b),
            stale_p50=float(np.median([x["e_stale"] for x in b])),
            cv_p50=float(np.median([x["e_cv"] for x in b])),
            cv_p90=float(np.percentile([x["e_cv"] for x in b], 90)),
            stale_frac05=float(np.mean([x["e_stale"] > 0.5 for x in b])),
            cv_frac05=float(np.mean([x["e_cv"] > 0.5 for x in b])),
            cv_frac10=float(np.mean([x["e_cv"] > 1.0 for x in b])))
    byst["%g" % d] = bands
    print("\n--- δ=%3.0f ms 按速度分层 ---" % (d * 1000))
    for k, v in bands.items():
        print("  %-7s n=%4d | stale p50 %.2f (>0.5 %.0f%%) | CV p50 %.2f p90 %.2f (>1m %.0f%%)"
              % (k, v["n"], v["stale_p50"], 100 * v["stale_frac05"],
                 v["cv_p50"], v["cv_p90"], 100 * v["cv_frac10"]))

# ---- 与盆地对照：δ=100ms 的 CV 残余 vs a4 的 50% 恢复半径 ρ ----
basin = None
try:
    a4 = json.load(open("experiments/a4/a4_robust.json"))
    rho = []
    for row in a4["rows"]:
        ra = row.get("rho_along")
        rl = row.get("rho_lat")
        if ra is not None and rl is not None and np.isfinite(ra) and np.isfinite(rl):
            rho.append(min(ra, rl))
    if rho:
        rho = np.array(rho)
        basin = dict(n=len(rho), rho_min_q10=float(np.percentile(rho, 10)),
                     rho_min_q50=float(np.percentile(rho, 50)),
                     rho_min_q90=float(np.percentile(rho, 90)))
        print("\n盆地 min(ρ_along, ρ_lat): q10 %.2f q50 %.2f q90 %.2f (n=%d)"
              % (basin["rho_min_q10"], basin["rho_min_q50"], basin["rho_min_q90"], basin["n"]))
except Exception as e:
    print("basin load failed:", e)

json.dump(dict(rows=rows, summary=summary, by_speed=byst, basin=basin,
               deltas=DELTAS, n=len(rows)),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)

# ---- 盆地判据：CV 残余是否真的"出盆地"（相对每帧自己的 ρ）----
# 用 a4 的每帧 ρ（50% 恢复半径），把 CV 残余投影到该帧的 along/lat 方向，
# 判断 |res_along|/ρ_along 与 |res_lat|/ρ_lat 是否超过 1（= 出盆）。
print("\n" + "=" * 100)
print("### 盆地判据：CV 残余 / 该帧 ρ  （>1 表示已出盆，单次 ICP 大概率失败）")
print("=" * 100)
try:
    a4 = json.load(open("experiments/a4/a4_robust.json"))
    # a4 帧与 lidar_poses 帧按 tk 最近匹配
    a4rows = a4["rows"]
    a4tk = np.array([x["tk"] for x in a4rows])
    a4yaw = np.array([x["yaw"] for x in a4rows])
    rho_a = np.array([x["rho_along"] for x in a4rows])
    rho_l = np.array([x["rho_lat"] for x in a4rows])
    for d in (0.10, 0.20):
        rr = [x for x in rows if abs(x["d_req"] - d) < 1e-9]
        frac = []
        for x in rr:
            j = int(np.argmin(np.abs(a4tk - x["tk"])))
            if abs(a4tk[j] - x["tk"]) > 0.25:
                continue
            ra, rl = rho_a[j], rho_l[j]
            th = a4yaw[j]
            # a4 的 along 方向 = 该帧航向（a4 的 yaw 存的是世界系航向）
            ca, sa = np.cos(th), np.sin(th)
            ex, ey = x["res_cv_xy"]
            along = ex * ca + ey * sa
            lat = -ex * sa + ey * ca
            if not (np.isfinite(ra) and np.isfinite(rl)) or ra <= 0 or rl <= 0:
                continue
            frac.append((abs(along) / ra, abs(lat) / rl))
        if frac:
            fa = np.array([f[0] for f in frac]); fl = np.array([f[1] for f in frac])
            out = np.maximum(fa, fl) > 1.0
            print("δ=%3.0f ms n=%d | |res|/ρ along p50 %.2f p90 %.2f | lat p50 %.2f p90 %.2f | 出盆 %.1f%%"
                  % (d * 1000, len(frac), np.median(fa), np.percentile(fa, 90),
                     np.median(fl), np.percentile(fl, 90), 100 * out.mean()))
            a4_basin = dict(d=float(d), n=len(frac), along_p50=float(np.median(fa)),
                            along_p90=float(np.percentile(fa, 90)),
                            lat_p50=float(np.median(fl)),
                            lat_p90=float(np.percentile(fl, 90)),
                            out_frac=float(out.mean()))
            basin.setdefault("cv_vs_rho", []).append(a4_basin)
except Exception as e:
    print("basin compare failed:", e)

# ---- xy 口径（部署是 3-DOF，主指标看 xy；z 另算）----
print("\n" + "=" * 100)
print("### xy 口径（3-DOF 部署主指标）：CV 残余 vs 盆地")
print("=" * 100)
print("   δ(ms) | stale_xy p50  p90 | CV_xy p50  p90  p99 | CV_xy>0.5  CV_xy>1m | 盆地q10=%.2f q50=%.2f"
      % (basin["rho_min_q10"], basin["rho_min_q50"]) if basin else "")
for d in DELTAS:
    rr = [x for x in rows if abs(x["d_req"] - d) < 1e-9]
    sa = np.array([x["e_stale_xy"] for x in rr]); ca = np.array([x["e_cv_xy"] for x in rr])
    print("%8.0f | %9.3f %6.3f | %7.3f %6.3f %6.3f | %8.0f%% %7.0f%%"
          % (d * 1000, np.median(sa), np.percentile(sa, 90),
             np.median(ca), np.percentile(ca, 90), np.percentile(ca, 99),
             100 * (ca > 0.5).mean(), 100 * (ca > 1.0).mean()))

# ---- 分速度档 xy（δ=100 ms）----
print("\n--- δ=100 ms 按速度分层（xy）---")
rr = [x for x in rows if abs(x["d_req"] - 0.10) < 1e-9]
xs = np.array([x["e_cv_xy"] for x in rr]); vs_ = np.array([x["v"] for x in rr])
for lo, hi in [(0, 1), (1, 4), (4, 6), (6, 8), (8, 12), (12, 40)]:
    m = (vs_ >= lo) & (vs_ < hi)
    if m.sum() < 5:
        continue
    print("  %2d-%2d m/s n=%4d | CV_xy p50 %.3f p90 %.3f max %.2f | >0.5 %.0f%% >1m %.0f%%"
          % (lo, hi, m.sum(), np.median(xs[m]), np.percentile(xs[m], 90), xs[m].max(),
             100 * (xs[m] > 0.5).mean(), 100 * (xs[m] > 1.0).mean()))

