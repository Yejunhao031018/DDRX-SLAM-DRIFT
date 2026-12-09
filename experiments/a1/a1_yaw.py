#!/usr/bin/env python3
"""A1-c：单次精配的【姿态】容忍度，与 CV 外推的姿态残余对照。

## 为什么这个实验决定论文的动机

A1 已证明：用因果 LIO 速度做匀速外推（CV），**平移**部分的延迟位移几乎被
完全消掉（δ=100 ms 残余 p50 0.009 m、p90 0.040 m），远小于盆地中位 0.85 m。

所以"延迟把先验推出盆地"如果只讲平移，是错的。

但姿态通道不同：CV 假设角速度恒定，残余
    δ=100 ms: p50 0.19°, p90 0.82°, p99 2.68°
    δ=200 ms: p50 0.35°, p90 1.49°, p99 4.62°
（a1_extrap.json 的 e_cv_ang）。

本实验测另一条曲线：**把姿态误差单独注入（平移 0），单次点对面精配什么时候崩**。
两条曲线一比，就能回答"延迟到底还能不能靠补偿解决"：
  若 ICP 的 yaw 容忍度 << CV 残余 yaw 的高分位，则补偿不够，必须恢复。

## 设计

  * 87 帧（与 a1_coarse 同批，base<0.12）
  * 注入纯航向误差 yaw ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10}°
    施加在 T_map_cinit 上：T0 = Rz(dyaw)·Tmc_true @ Tcb
    这是"世界系航向先验错"的等价形式（对应 T_map_cinit 的 yaw 估计偏差）
  * 两种平移量：d=0（隔离姿态）与 d=0.5 m（沿航向，两者叠加）
  * 对照：pure（单次 3-DOF 精配）/ ours（部署相关搜索 + 单次精配）
  * 判据 fail := e − base > 0.10 m，base<0.12
  * 误差用【本体系】相对位姿 inv(T)·Ttrue（绝不用 T·inv(Ttrue)：位姿离原点
    数百米时 0.05° 的姿态误差会被杠杆臂放大成 0.3 m 的假位移）

输出 experiments/a1/a1_yaw.json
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
OUT = "experiments/a1/a1_yaw.json"
SEED = 20261210
rng = np.random.default_rng(SEED)

WIN = {
    "track": dict(r=1.0, s=0.5, yr=5.0, ys=2.5),
    "reloc": dict(r=5.0, s=0.5, yr=15.0, ys=5.0),
}
YAW_DEG = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]
DMAGS = [0.0, 0.5]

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


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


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
    """本体系相对平移误差 = 点云自身被挪了多远（无杠杆放大）。"""
    return float(np.linalg.norm((np.linalg.inv(T) @ ref)[:3, 3]))


def err_ang(T, ref):
    """本体系相对转角误差（度）。"""
    Rr = (np.linalg.inv(T) @ ref)[:3, :3]
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec())))


def make_prior(Tmc, dmag, dyaw_deg, dvec):
    a = np.radians(dyaw_deg)
    Rz = np.eye(3)
    Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T = Tmc.copy()
    T[:3, :3] = Rz @ Tmc[:3, :3]
    T[:3, 3] = Tmc[:3, 3] + np.array([dvec[0], dvec[1], 0.0]) * dmag
    return T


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
    return T, inl, rms, (time.perf_counter() - t) * 1000


def pick_window(dmag, dyaw):
    for name in ("track", "reloc"):
        w = WIN[name]
        if dmag <= w["r"] + 1e-6 and dyaw <= w["yr"] + 1e-6:
            return name
    return None


REP = Reporter("A1-c 姿态容忍度", total=len(scans))
rows = []
for si, (ta, xyz) in enumerate(scans):
    tk = ta - t0
    if tk < 2 or tk > tr[-1] - 2:
        continue
    Tbody = pose_at(tk)
    Tcb = odom_at(ta)
    Ttrue = ML.compose(Tbody, ML.t_inverse(Tcb))
    src = ML.voxel_downsample((Ttrue[:3, :3].T @ (xyz - Ttrue[:3, 3]).T).T, 0.10)
    if len(src) < 150:
        continue
    Tb, ib, rb_, _ = run_pure(src, Ttrue)
    base = err(Tb, Ttrue)
    if base > 0.12:
        continue
    i0 = int(np.clip(np.searchsorted(ts_, ta), 1, len(ts_) - 2))
    vvec = (tvec[i0 + 1, :2] - tvec[i0 - 1, :2]) / (ts_[i0 + 1] - ts_[i0 - 1])
    sp = float(np.linalg.norm(vvec))
    h = vvec / sp if sp > 0.2 else np.array([1.0, 0.0])

    rec = dict(tk=float(tk), base=float(base), v=sp, cases={})
    for dmag in DMAGS:
        for yd in YAW_DEG:
            T0 = make_prior(Ttrue, dmag, yd, h)
            Tp, ip, rp_, tp = run_pure(src, T0)
            wname = pick_window(dmag, yd)
            key = "d%g_y%g" % (dmag, yd)
            d = dict(dmag=dmag, dyaw=yd, win=wname,
                     pure=err(Tp, Ttrue), pure_ang=err_ang(Tp, Ttrue),
                     pure_inl=float(ip), t_pure=float(tp))
            if wname is not None:
                Tm, im, rm, tm = run_ours(src, T0, wname)
                d.update(ours=err(Tm, Ttrue), ours_ang=err_ang(Tm, Ttrue),
                         ours_inl=float(im), ours_rms=float(rm), t_ours=float(tm))
            rec["cases"][key] = d
    rows.append(rec)
    REP.update(si + 1, note="帧 %d tk=%.0f base=%.3f" % (len(rows), tk, base))

n = len(rows)
print("\n干净帧 %d" % n, flush=True)


def boot_ci(flags, B=2000):
    a = np.array(flags, float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(a), (B, len(a)))
    m = a[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summary = {}
print("\n%-6s %-6s | %-26s | %-26s" %
      ("d(m)", "yaw", "pure fail / err_med / ang_med", "ours fail / err_med"))
for dmag in DMAGS:
    for yd in YAW_DEG:
        key = "d%g_y%g" % (dmag, yd)
        cs = [x["cases"][key] for x in rows]
        pf = [c["pure"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
        pe = np.array([c["pure"] for c in cs])
        pa = np.array([c["pure_ang"] for c in cs])
        s = dict(dmag=dmag, dyaw=yd, n=n, win=cs[0]["win"],
                 pure_fail=float(np.mean(pf)), pure_ci=boot_ci(pf),
                 pure_err_med=float(np.median(pe)),
                 pure_err_p90=float(np.percentile(pe, 90)),
                 pure_ang_med=float(np.median(pa)),
                 t_pure=float(np.median([c["t_pure"] for c in cs])))
        line = "%-6g %-6g | %4.0f%% (%2.0f-%2.0f) p50 %.2f rot %.2f°" % (
            dmag, yd, 100 * s["pure_fail"], 100 * s["pure_ci"][0], 100 * s["pure_ci"][1],
            s["pure_err_med"], s["pure_ang_med"])
        if cs[0]["win"] is not None:
            of = [c["ours"] - x["base"] > 0.10 for c, x in zip(cs, rows)]
            oe = np.array([c["ours"] for c in cs])
            s.update(ours_fail=float(np.mean(of)), ours_ci=boot_ci(of),
                     ours_err_med=float(np.median(oe)),
                     ours_err_p90=float(np.percentile(oe, 90)),
                     ours_ang_med=float(np.median([c["ours_ang"] for c in cs])),
                     t_ours=float(np.median([c["t_ours"] for c in cs])))
            line += " | %4.0f%% (%2.0f-%2.0f) p50 %.2f" % (
                100 * s["ours_fail"], 100 * s["ours_ci"][0], 100 * s["ours_ci"][1],
                s["ours_err_med"])
        else:
            s.update(ours_fail=None)
            line += " | -- 超出窗口"
        summary[key] = s
        print(line, flush=True)

# ---- 与 CV 姿态残余对照：判"补偿是否足够" ----
cv = {}
try:
    a1 = json.load(open("experiments/a1/a1_extrap.json"))
    for k in ("0.1", "0.2"):
        cv[k] = dict(p50=a1["summary"][k]["cv_ang"]["p50"],
                     p90=a1["summary"][k]["cv_ang"]["p90"],
                     p99=a1["summary"][k]["cv_ang"]["p99"])
except Exception as e:
    print("CV 对照读取失败：", e)

print("\n" + "=" * 88)
print("### 关键对照：单次精配的 yaw 容忍 vs CV 外推的 yaw 残余")
print("=" * 88)
for dmag in DMAGS:
    xs = [(yd, summary["d%g_y%g" % (dmag, yd)]["pure_fail"]) for yd in YAW_DEG]
    # 50% 失败所处的 yaw（线性插值）
    knee = None
    for (y0, f0), (y1, f1) in zip(xs, xs[1:]):
        if f0 < 0.5 <= f1:
            knee = y0 + (0.5 - f0) / (f1 - f0) * (y1 - y0)
            break
    if knee is None and xs[0][1] >= 0.5:
        knee = xs[0][0]
    print("平移 d=%.1f m 时，单次精配 50%% 失败的 yaw = %s"
          % (dmag, ("%.2f°" % knee) if knee is not None else ">%.1f°" % YAW_DEG[-1]))
for k, v in cv.items():
    print("CV 外推残余 yaw（δ=%s ms）: p50 %.2f° p90 %.2f° p99 %.2f°"
          % (float(k) * 1000, v["p50"], v["p90"], v["p99"]))

json.dump(dict(rows=rows, summary=summary, n=n, win=WIN,
               yaw_deg=YAW_DEG, dmags=DMAGS, cv_ang=cv),
          open(OUT, "w"), indent=1)
print("\n-> %s" % OUT)
REP.done("%d 帧 × %d yaw × %d 平移" % (n, len(YAW_DEG), len(DMAGS)))
