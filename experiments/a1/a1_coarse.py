#!/usr/bin/env python3
"""A1-b：真实粗差先验下的恢复曲线（先把"延迟"换成"先验缺失/粗差"的证据）。

## 为什么换口径（A1 的实测结论）

A1 量化了"延迟位移"：
  * 本 bag 的 /cloud_registered 与 /aft_mapped_to_init 时间戳中位差 1.4 ms，
    真实 δ 不存在；之前论文里的所有"延迟"都是人为注入的位移。
  * 用**因果** LIO 速度做匀速外推（CV），δ=100 ms 时先验位移残余中位 0.011 m、
    p90 0.043 m —— 远小于盆地（ρ 中位 ~0.85 m）。
  见 experiments/a1/a1_extrap.json。

所以"延迟"不能作为主因。真正把先验推到盆外的，是**先验错误/缺失**：
  * /initialpose 6 条：起点 yaw 差 178°，后续几条与地图真值差
    5.8 / 12.0 / 266.6 / 372.2 / 419.5 m（frame_id 写着 map，实际是另一套世界系）；
  * LOST 期间 T 被冻结，车继续跑，误差以 v·t_freeze 增长（8 s × 5 m/s = 40 m）。

## 本实验做什么

用**真实点云**（/cloud_registered）+ **真实量级的粗差先验**，测恢复曲线：
  粗差施加在 T_map_cinit 上（世界系平移 + 航向），这与 /initialpose 出错、
  与 LOST 冻结后的情形是同一个数学模型：
      T0 = (T_map_cinit_true ⊕ 粗差) · T_cb ,
      T_map_body = T_map_cinit · T_cb   ⇒  先验平移误差 = 粗差量（严格相等）。

对照组：
  pure  : 单次点对面精配（±0.4 m 对应，30 次迭代，3-DOF），即"只依赖先验"
  ours  : 线上三套窗口之一的相关搜索 + 单次点对面精配
          （track ±1 / reloc ±5 / recover ±12，与 map_localizer 参数完全一致）

窗口按【先验误差量级】分配，这就是部署里由状态机选窗口的同一逻辑：
  跟踪态  corr_range=1.0 step=0.5, yaw ±5 step 2.5
  重定位  corr_range=5.0 step=0.5, yaw ±15 step 5.0
  找回    corr_range=12.0 step=1.0, yaw ±5  step 2.5   （yaw 收窄的理由见代码注释：
          T_map_cinit 近似常量 ⇒ LIO 世界系跳变是纯刚性平移）
超出所有窗口的（如 12 m + 15°）需要全局重定位（Scan Context + 三级搜索），
不在本文方法范围内 —— 脚本会单独标注，不计入"本方法失败"。

判据同论文：fail := e − base > 0.10 m，只用 base < 0.12 m 的干净帧。
base 为真值先验下的 3-DOF 精配误差（部署是 3-DOF，z 另见 A5-z）。

输出 experiments/a1/a1_coarse.json
"""
import json
import os
import sys
import time

import numpy as np
import rosbag
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, "src/lidar_localization/scripts")
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:
    class Reporter:
        def __init__(self, *a, **k):
            pass
        def update(self, *a, **k):
            pass
        def log(self, *a, **k):
            pass
        def done(self, *a, **k):
            pass


MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = "experiments/a1/a1_coarse.json"
SEED = 20261209
rng = np.random.default_rng(SEED)

# 线上参数（与 map_localizer.get_param 默认值逐项一致）
WIN = {
    "track":   dict(r=1.0,  s=0.5, yr=5.0,  ys=2.5),
    "reloc":   dict(r=5.0,  s=0.5, yr=15.0, ys=5.0),
    "recover": dict(r=12.0, s=1.0, yr=5.0,  ys=2.5),
}

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print("map vox0.25=%d" % len(mp25), flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]
eul = Rot.from_quat(qq).as_euler("ZYX", degrees=True)


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


# ---- 载入扫描 + LIO 里程 ----
bg = rosbag.Bag(BAG)
od = []
scans = []
i = 0
for topic, m, _ in bg.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
    if topic == "/aft_mapped_to_init":
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = [p.x, p.y, p.z]
        od.append((m.header.stamp.to_sec(), T))
    else:
        if i % 30 == 0 and i >= 30:
            n, ps = m.width * m.height, m.point_step
            dt = np.dtype({"names": [f.name for f in m.fields],
                           "formats": ["<f4"] * len(m.fields),
                           "offsets": [f.offset for f in m.fields], "itemsize": ps})
            rb = np.frombuffer(m.data, dtype=dt, count=n)
            xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
            xyz = xyz[np.isfinite(xyz).all(1)]
            scans.append((m.header.stamp.to_sec(), xyz))
        i += 1
bg.close()
od.sort(key=lambda x: x[0])
ot = np.array([t for t, _ in od])
t0 = ts_[0]
print("scans=%d odom=%d" % (len(scans), len(od)), flush=True)


def odom_at(t):
    k = int(np.clip(np.searchsorted(ot, t), 1, len(ot) - 1))
    return od[k - 1][1] if abs(ot[k - 1] - t) < abs(ot[k] - t) else od[k][1]


def err(T, ref):
    """传感器本体系下的相对平移误差（= 点云被挪了多远）。"""
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


def make_prior(Tmc, dmag, dyaw_deg, direction):
    """在 T_map_cinit 上施加世界系粗差：平移 dmag（单位方向）+ 航向 dyaw。

    这就是 /initialpose 出错时的等价形式：
        state["T"] = pending · inv(T_cb)  → T_map_cinit 被直接改写。
    """
    a = np.radians(dyaw_deg)
    Rz = np.eye(3)
    Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    Tmc0 = Tmc.copy()
    Tmc0[:3, :3] = Rz @ Tmc[:3, :3]
    Tmc0[:3, 3] = Tmc[:3, 3] + np.array([direction[0], direction[1], 0.0]) * dmag
    return Tmc0


def pick_window(dmag, dyaw):
    """按先验误差量级选部署窗口（= 状态机逻辑）。None 表示超出本方法范围。"""
    for name in ("track", "reloc"):
        w = WIN[name]
        if dmag <= w["r"] - 1e-9 and dyaw <= w["yr"] - 1e-9:
            return name
    if dmag <= WIN["recover"]["r"] - 1e-9 and dyaw <= WIN["recover"]["yr"] - 1e-9:
        return "recover"
    return None


def run_pure(src, T0):
    t = time.perf_counter()
    T, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, T0.copy(),
                                    max_dist=0.4, iters=30, dof=(2, 3, 4))
    return T, inl, rms, (time.perf_counter() - t) * 1000


def run_ours(src, T0, wname):
    w = WIN[wname]
    t = time.perf_counter()
    T, inl, rms, sc, sc0 = ML.correlative_multiscale_align(
        src, mp25, mn25, tree25, T0.copy(),
        corr=(w["r"], w["s"]), corr_yaw=(w["yr"], w["ys"]),
        fine=(0.4, 30), constrain_3dof=True, prefer_init=False)
    return T, inl, rms, sc, sc0, (time.perf_counter() - t) * 1000


# 粗差网格：覆盖实测 /initialpose 量级（0.09 / 5.8 / 12 m）与亚米级
DMAGS = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
DYAWS = [0.0, 5.0, 15.0]
CASES = [(d, y) for d in DMAGS for y in DYAWS]
DIRS = {"along": None, "lat": None}     # 方向在逐帧里按速度算

REP = Reporter("A1-b 粗差先验恢复", total=len(scans))
rows = []
for si, (ta, xyz) in enumerate(scans):
    tk = ta - t0
    if tk < 2 or tk > tr[-1] - 2:
        continue
    Tbody = pose_at(tk)
    Tcb = odom_at(ta)
    Ttrue = ML.compose(Tbody, ML.t_inverse(Tcb))     # T_map_cinit 真值
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    # base：真值先验下的 3-DOF 精配（部署口径）
    Tb, ib, rb_, _ = run_pure(src, Ttrue)
    base = err(Tb, Ttrue)
    if base > 0.12:
        continue

    # 方向：沿速度 / 垂直速度（用相邻帧中心差分求速度方向，只用于构造粗差方向）
    i0 = int(np.clip(np.searchsorted(ts_, ta), 1, len(ts_) - 2))
    vvec = (tvec[i0 + 1, :2] - tvec[i0 - 1, :2]) / (ts_[i0 + 1] - ts_[i0 - 1])
    sp = float(np.linalg.norm(vvec))
    h = vvec / sp if sp > 0.2 else np.array([1.0, 0.0])
    DIRS["along"] = h
    DIRS["lat"] = np.array([-h[1], h[0]])

    rec = dict(tk=float(tk), base=float(base), n=int(len(src)),
               v=sp, rp=float(max(abs(eul[i0, 1]), abs(eul[i0, 2]))),
               x=float(Tbody[0, 3]), y=float(Tbody[1, 3]), cases={})
    for dname, dvec in DIRS.items():
        for dmag, dyaw in CASES:
            T0 = make_prior(Ttrue, dmag, dyaw, dvec)
            e0 = err(T0, Ttrue)
            Tp, ip, rp, tp = run_pure(src, T0)
            wname = pick_window(dmag, dyaw)
            key = "%s_d%g_y%g" % (dname, dmag, dyaw)
            if wname is None:
                rec["cases"][key] = dict(dname=dname, dmag=dmag, dyaw=dyaw,
                                         win=None, e0=float(e0),
                                         pure=float(err(Tp, Ttrue)), pure_inl=float(ip),
                                         t_pure=float(tp))
            else:
                Tm, im, rm, sc, sc0, tm = run_ours(src, T0, wname)
                rec["cases"][key] = dict(dname=dname, dmag=dmag, dyaw=dyaw,
                                         win=wname, e0=float(e0),
                                         pure=float(err(Tp, Ttrue)), pure_inl=float(ip),
                                         ours=float(err(Tm, Ttrue)), ours_inl=float(im),
                                         ours_rms=float(rm),
                                         gain=float(sc / max(sc0, 1e-9)),
                                         t_pure=float(tp), t_ours=float(tm))
    rows.append(rec)
    REP.update(si + 1, note="帧 %d tk=%.0f base=%.3f" % (len(rows), tk, base))

n = len(rows)
print("\n干净帧 %d（base<0.12，3-DOF）" % n, flush=True)


def boot_ci(flags, B=2000):
    a = np.array(flags, float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(a), (B, len(a)))
    m = a[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {}
print("\n%-6s %-5s %-4s | %-24s | %-24s" %
      ("dir", "d(m)", "yaw", "pure fail / err_med", "ours fail / err_med"))
for dname in ("along", "lat"):
    for dmag, dyaw in CASES:
        key = "%s_d%g_y%g" % (dname, dmag, dyaw)
        cs = [x["cases"][key] for x in rows]
        pf = [c["pure"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
        pe = np.array([c["pure"] for c in cs])
        wname = cs[0]["win"]
        s = dict(dname=dname, dmag=dmag, dyaw=dyaw, win=wname, n=n,
                 e0_med=float(np.median([c["e0"] for c in cs])),
                 pure_fail=float(np.mean(pf)), pure_ci=boot_ci(pf),
                 pure_err_med=float(np.median(pe)),
                 pure_err_p90=float(np.percentile(pe, 90)),
                 t_pure=float(np.median([c["t_pure"] for c in cs])))
        if wname is not None:
            of = [c["ours"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
            oe = np.array([c["ours"] for c in cs])
            s.update(ours_fail=float(np.mean(of)), ours_ci=boot_ci(of),
                     ours_err_med=float(np.median(oe)),
                     ours_err_p90=float(np.percentile(oe, 90)),
                     ours_inl_med=float(np.median([c["ours_inl"] for c in cs])),
                     gain_p50=float(np.median([c["gain"] for c in cs])),
                     t_ours=float(np.median([c["t_ours"] for c in cs])))
            print("%-6s %-5g %-4g | %4.0f%% (%2.0f-%2.0f) p50 %.2f p90 %.2f | %4.0f%% (%2.0f-%2.0f) p50 %.2f p90 %.2f  [%s]"
                  % (dname, dmag, dyaw,
                     100 * s["pure_fail"], 100 * s["pure_ci"][0], 100 * s["pure_ci"][1],
                     s["pure_err_med"], s["pure_err_p90"],
                     100 * s["ours_fail"], 100 * s["ours_ci"][0], 100 * s["ours_ci"][1],
                     s["ours_err_med"], s["ours_err_p90"], wname))
        else:
            s.update(ours_fail=None, ours_ci=None)
            print("%-6s %-5g %-4g | %4.0f%% (%2.0f-%2.0f) p50 %.2f p90 %.2f | %s"
                  % (dname, dmag, dyaw,
                     100 * s["pure_fail"], 100 * s["pure_ci"][0], 100 * s["pure_ci"][1],
                     s["pure_err_med"], s["pure_err_p90"],
                     "-- 超出所有窗口，需全局重定位（不计入本方法）"))
        summary[key] = s

# ---- 与 A1 的延迟位移对照：为什么改口径 ----
delay_ref = None
try:
    a1 = json.load(open("experiments/a1/a1_extrap.json"))
    delay_ref = {k: dict(stale_xy_p50=v["stale_xy"]["p50"],
                         cv_xy_p50=v["cv_xy"]["p50"],
                         cv_xy_p90=v["cv_xy"]["p90"],
                         basin_q50=a1["basin"]["rho_min_q50"])
                 for k, v in a1["summary"].items()}
    print("\n延迟位移（A1，因果 CV）对照：δ=100 ms 先验位移 p50 %.3f m / p90 %.3f m"
          % (delay_ref["0.1"]["cv_xy_p50"], delay_ref["0.1"]["cv_xy_p90"]))
    print("  粗差先验量级：/initialpose 实测 0.09 / 5.84 / 11.99 / 266.6 / 372.2 / 419.5 m")
except Exception as e:
    print("A1 对照读取失败：", e)

json.dump(dict(rows=rows, summary=summary, n=n, win=WIN,
               cases=[[a, b] for a, b in CASES], delay_ref=delay_ref),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d 工况 × 2 方向" % (n, len(CASES)))
