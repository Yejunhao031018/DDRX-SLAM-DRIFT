#!/usr/bin/env python3
"""A3 补充基线：在主表同一协议下加入四个「真基线」，堵住"只对比最弱基线"的质疑。

与 a3_final_newmetric.py 完全同一协议，可直接并表：
  - 同一批帧（每 30 帧取一帧，loc_robust.bag，tk>=30）→ 78 帧 / 69 干净
  - 同一先验地图 map/loc_robust_1123_222906
  - 同一偏移注入（沿航向 d ∈ {0,0.5,...,3.0} m，无延迟）
  - 同一判据 fail := e(d) - base > 0.10 m，base := e(0) < 0.12 m
  - 同一误差度量 ΔT = inv(T_est) @ T_true（本体系，见论文 §II）

方法：
  pure  : 单次点对面 ICP（论文现有基线，最弱）
  ndt   : NDT 后端（1.0 m 体素，原始点建图）+ 单次，检验结论是否只是 ICP 的巧合
  kicp  : 多起点 ICP，K=9（±2 m / 3×3 平移种子），论文声称 K>=3 超预算的那条路线
  sc_icp: Scan Context 全局检索（真实扫描建库、留出查询）+ 单次 ICP
  sc_ours: Scan Context 粗位姿 -> 我们的搜索 + 单次精配（实际系统组合）
  ours  : 批量距离场搜索 + 单次精配（论文方法）

两条难度线（必须分开讲，否则不公平）：
  A. 有粗先验（truth+d）：pure / ndt / kicp / ours 都在这条线上。
  B. 无任何先验（全局重定位）：只有 SC 系列在这条线上，与 d 无关。

输出 experiments/a3/a3_baselines.json。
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
import ndt as NDT
import scan_context as SC

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:                                    # 进度上报是可选装饰，不能影响实验
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass
        def fail(self, *a, **k): pass


MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"
OUT = "experiments/a3/a3_baselines.json"
SC_DB = "experiments/a3/a3_sc_db_real.npz"
LIMIT = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--limit=")), 0))
OFFS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
FAIL_M, BASE_M = 0.10, 0.12
K_ICP = 9

# ---------------------------------------------------------------- 地图与真值
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50)
tree50 = cKDTree(mp50)
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print(f"map: vox0.50={len(mp50)}  vox0.25={len(mp25)}", flush=True)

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


def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1] - e)
    return (np.array([c(tk + e) for c in cs_t]) -
            np.array([c(tk - e) for c in cs_t])) / (2 * e)


# ---------------------------------------------------------------- NDT 地图
# 配置取自 a3_ndt_sweep.py 的完整协议扫描（9 个配置 × 78 帧 × 7 偏移）：
#   1.0 m 体素 / min_eig=0.50 / 3-DOF 是最好的一组（d>0 平均失败 65.7%）。
# 关键坑：用 0.5 m 降采样点建 0.5 m 体素 + min_points=5 会把体素全过滤掉
# （体素数=0，align 恒返回 0 内点）；min_eig=1e-3 在墙面主导的地图上把协方差
# 压成薄片，d=0.5 m 就 100% 失败（那是在测参数，不是在测 NDT）。
t0 = time.perf_counter()
ndt_map = NDT.NDTMap(raw.copy(), resolution=1.0, min_points=5, min_eig=0.50)
print(f"ndt map: {len(ndt_map.mu_arr)} 体素 (1.0m/eig0.50), "
      f"{time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------- 读全部扫描
print("reading bag ...", flush=True)
frames = []
bg = rosbag.Bag(BAG)
i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    n, ps = m.width * m.height, m.point_step
    dt = np.dtype({"names": [f.name for f in m.fields],
                   "formats": ["<f4"] * len(m.fields),
                   "offsets": [f.offset for f in m.fields], "itemsize": ps})
    rb = np.frombuffer(m.data, dtype=dt, count=n)
    xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
    xyz = xyz[np.isfinite(xyz).all(1)]
    frames.append((m.header.stamp.to_sec() - ts_[0], xyz))
    i += 1
bg.close()
print(f"bag frames={len(frames)}", flush=True)

# a3 协议帧（与 a3_final_newmetric 同：i%30==0 且 i>=30）
proto_idx = [j for j in range(len(frames)) if j % 30 == 0 and j >= 30]
if LIMIT:
    proto_idx = proto_idx[:LIMIT]
proto_set = set(proto_idx)
print(f"protocol frames={len(proto_idx)}", flush=True)


# ---------------------------------------------------------------- Scan Context 库（真实扫描）
def build_sc_db():
    """用真实扫描建库（不用地图虚拟扫描：实测虚拟扫描的 80 m 球包含穿墙点，
    与真实可见表面严重失配，top-1 位置误差中位 107 m，不可用）。
    留出：a3 协议帧一律不进库，避免自匹配。"""
    descs, rks, Ts, yaws = [], [], [], []
    for j in range(0, len(frames), 4):
        if j in proto_set:
            continue
        tk, xyz = frames[j]
        Tk = pose_at(tk)
        ps_s = (Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T
        if len(ps_s) < 200:
            continue
        d = SC.compute_descriptor(ps_s)
        if d.max() <= 0:
            continue
        descs.append(d); rks.append(SC.ring_key(d))
        Ts.append(Tk); yaws.append(SC.yaw_from_R(Tk[:3, :3]))
    np.savez(SC_DB, descriptors=np.array(descs, np.float32),
             ring_keys=np.array(rks, np.float32),
             poses=np.array(Ts), yaws=np.array(yaws))
    print(f"SC db built from real scans: {len(descs)} 帧", flush=True)


if not os.path.exists(SC_DB):
    build_sc_db()
sc_db = SC.ScanContextDB.load(SC_DB)
print(f"SC db: {len(sc_db.poses)} 帧", flush=True)


def sc_query_topk(pts_sensor, k=20):
    """返回 (T_map_body 或 None, distance)。与 scan_context.ScanContextDB.query 同逻辑，
    但把 k 显式化，便于复现。"""
    Iq = SC.compute_descriptor(pts_sensor)
    if Iq.max() <= 0 or len(sc_db.poses) == 0:
        return None, None
    rk = SC.ring_key(Iq)
    _, idxs = sc_db.tree.query(rk, k=min(k, len(sc_db.poses)))
    idxs = np.atleast_1d(idxs)
    bi, bd, bsh = -1, 1e9, 0
    for j in idxs:
        d, sh = SC.distance(Iq, sc_db.descriptors[j])
        if d < bd:
            bi, bd, bsh = int(j), d, sh
    dyaw = SC.yaw_offset_from_shift(bsh)
    yaw = sc_db.yaws[bi] + dyaw
    T = sc_db.poses[bi].copy()
    T[:3, :3] = ML.rot_z(np.degrees(yaw))   # rot_z 入参是【度】
    return T, float(bd)


def sc_fix_pose(T_sc, z_guess, R_guess):
    """SC 只给 xy + 绝对 yaw；z 与 roll/pitch 用查询帧先验对齐。

    这不是给 SC 特惠，而是同一信息口径：本实验的偏移只加在水平方向，
    pure/ndt/kicp/ours 的初值 z 与姿态都来自真值先验。若 SC 单独带着库帧的
    z/roll/pitch（实测 z 差 0.4 m、姿态差 0.89°，而 max_dist=0.4），
    ICP 会因对应点门失配而"假失败"，测到的就不是搜索能力。
    这与论文 §VI「T_map_cinit 的 roll/pitch/z 是常量约定」是同一个事实。
    """
    T = T_sc.copy()
    T[2, 3] = z_guess
    yaw = np.arctan2(T_sc[1, 0], T_sc[0, 0])
    # 取查询帧的 roll/pitch，把它的 yaw 换成 SC 给的绝对 yaw
    rpy = Rot.from_matrix(R_guess).as_euler("ZYX", degrees=False)
    T[:3, :3] = Rot.from_euler("ZYX", [yaw, rpy[1], rpy[2]], degrees=False).as_matrix()
    return T


# ---------------------------------------------------------------- 搜索原语（同 a3_final_newmetric）
def search_batched(tree, src, T0, rng, step, yaw_rng, yaw_step, sigma=0.5, nscore=200):
    """绕位姿自身旋转的批量距离场搜索；sigma_eff = max(sigma, 1.5*step)。"""
    s = src[::max(1, len(src) // nscore)][:nscore]
    M = len(s)
    sigma = max(sigma, 1.5 * step)
    p0 = (T0[:3, :3] @ s.T).T
    t0_ = T0[:3, 3]
    xs = np.arange(-rng, rng + 1e-9, step)
    yaws = np.arange(-yaw_rng, yaw_rng + 1e-9, yaw_step)
    cands = [(dx, dy, dyaw) for dx in xs for dy in xs for dyaw in yaws]
    C = len(cands)
    cs_ = np.cos(np.radians([c[2] for c in cands]))
    sn_ = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands])
    dys = np.array([c[1] for c in cands])
    x0 = np.tile(p0[:, 0], C); y0 = np.tile(p0[:, 1], C); z0 = np.tile(p0[:, 2], C)
    cx = np.repeat(cs_, M); sx = np.repeat(sn_, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M)
    P = np.empty((C * M, 3))
    P[:, 0] = x0 * cx - y0 * sx + t0_[0] + ddx
    P[:, 1] = x0 * sx + y0 * cx + t0_[1] + ddy
    P[:, 2] = z0 + t0_[2]
    d, _ = tree.query(P, workers=-1)
    sc_ = np.exp(-(d * d) / (sigma * sigma)).reshape(C, M).sum(1)
    return cands[int(np.argmax(sc_))]


def apply_cand(T0, dx, dy, dyaw):
    T = T0.copy()
    T[:3, :3] = ML.rot_z(dyaw) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dx, dy, 0.0])
    return T


def ours_from(T0, src):
    """粗网格(±3m/1.0m, yaw±6/3°) -> 细网格(±1m/0.25m, yaw±3/1.5°) -> 单次精配。"""
    t = time.perf_counter()
    dx, dy, dyaw = search_batched(tree50, src, T0, 3.0, 1.0, 6.0, 3.0)
    Tb = apply_cand(T0, dx, dy, dyaw)
    dx, dy, dyaw = search_batched(tree50, src, Tb, 1.0, 0.25, 3.0, 1.5)
    Ts = apply_cand(Tb, dx, dy, dyaw)
    t_search = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    Tf, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    return Tf, t_search, (time.perf_counter() - t) * 1000, inl, rms


def multi_start_icp(T0, src, seeds, heading):
    """多起点 ICP，取精配 rms 最小者。

    种子按给定列表布置。两种布法都要报，否则会被说成打稻草人：
      k9  : 世界轴 ±2 m 3×3（最常见的朴素做法，但偏移是沿航向的，会落在格点之间）
      k25 : 沿航向 ±3 m、每 1.5 m 一档 5 档 + 横向 ±1.5 m 3 档 5×3
            —— 与我们搜索窗同覆盖、同间距，只把「批量打分」换成「逐个 ICP」。
    这是论文 §V 用「K>=3 超预算」一句话否掉的路线，这里实测它到底行不行。
    """
    t = time.perf_counter()
    best, best_rms, best_inl = None, 1e18, 0.0
    for a, b in seeds:                    # a 沿航向，b 横向
        Ti = T0.copy()
        Ti[:3, 3] = Ti[:3, 3] + heading * a + np.array([-heading[1], heading[0], 0.0]) * b
        T_, inl_, rms_ = ML.point_to_plane(src, mp25, mn25, tree25, Ti,
                                           max_dist=0.4, iters=30)
        if rms_ < best_rms:
            best, best_rms, best_inl = T_, rms_, inl_
    return best, (time.perf_counter() - t) * 1000, best_inl, best_rms


# k9：世界轴 3×3，±2 m（朴素做法）
SEEDS_K9 = [(a, b) for a in np.linspace(-2.0, 2.0, 3)
            for b in np.linspace(-2.0, 2.0, 3)]
# k25：沿航向 ±3 m/1.5 m（5 档）× 横向 ±1.5 m/1.5 m（3 档）= 15 个种子
SEEDS_ALONG = [(a, b) for a in np.linspace(-3.0, 3.0, 5)
               for b in np.linspace(-1.5, 1.5, 3)]


def err_against(T_est, T_true):
    return float(np.linalg.norm((np.linalg.inv(T_est) @ T_true)[:3, 3]))


# ---------------------------------------------------------------- 主循环
REP = Reporter("A3 基线对照", total=len(proto_idx))
rows = []
nskip = 0
for n_, j in enumerate(proto_idx):
    tk, xyz = frames[j]
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk)
    sp = float(np.linalg.norm(vv[:2]))
    if len(src) < 150 or sp < 0.5:
        nskip += 1
        REP.update(n_ + 1, note=f"跳过 tk={tk:.0f}")
        continue
    h = vv[:2] / sp
    h3 = np.array([h[0], h[1], 0.0])

    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(), max_dist=0.4, iters=30)
    base = err_against(Tb0, Tk)

    # --- 线 B：全局重定位（与 d 无关，一次）
    t = time.perf_counter()
    T_sc, sc_d = sc_query_topk((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T)
    t_sc = (time.perf_counter() - t) * 1000
    if T_sc is not None:
        sc_pos_err = float(np.linalg.norm(T_sc[:3, 3] - Tk[:3, 3]))
        # 同一信息口径：z 与 roll/pitch 用查询帧先验，SC 只给 xy + 绝对 yaw
        T_sc = sc_fix_pose(T_sc, Tk[2, 3], Tk[:3, :3])
        T_sci, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, T_sc.copy(),
                                        max_dist=0.4, iters=30)
        e_sc_icp = err_against(T_sci, Tk)
        T_sco, _, _, _, _ = ours_from(T_sc.copy(), src)
        e_sc_ours = err_against(T_sco, Tk)
    else:
        sc_pos_err = e_sc_icp = e_sc_ours = float("nan")

    rec = {"tk": float(tk), "sp": sp, "base": base, "n": int(len(src)),
           "sc_ok": bool(T_sc is not None),
           "sc_dist": (sc_d if sc_d is not None else None),
           "sc_pos_err": sc_pos_err, "t_sc": float(t_sc),
           "e_sc_icp": e_sc_icp, "e_sc_ours": e_sc_ours}

    for off in OFFS:
        T0 = Tk.copy()
        T0[:3, 3] = T0[:3, 3] + h3 * off

        t = time.perf_counter()
        Tp, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, T0.copy(),
                                     max_dist=0.4, iters=30)
        t_pure = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        Tn, _, _ = ndt_map.align(src, T0.copy(), iters=50, max_rot=0.5, max_t=1.5,
                                 dof=(2, 3, 4))
        t_ndt = (time.perf_counter() - t) * 1000

        if off > 0:
            Tk9, t_k9, inl_k9, rms_k9 = multi_start_icp(T0, src, SEEDS_K9, h3)
            Tk25, t_k25, inl_k25, rms_k25 = multi_start_icp(T0, src, SEEDS_ALONG, h3)
        else:
            Tk9, t_k9, inl_k9, rms_k9 = Tp, t_pure, 1.0, 0.0
            Tk25, t_k25, inl_k25, rms_k25 = Tp, t_pure, 1.0, 0.0

        Tf, t_s, t_f, inl, rms = ours_from(T0, src)

        rec[f"off{off}"] = dict(
            pure=err_against(Tp, Tk), ndt=err_against(Tn, Tk),
            kicp=err_against(Tk9, Tk), kicp_along=err_against(Tk25, Tk),
            ours=err_against(Tf, Tk),
            t_pure=float(t_pure), t_ndt=float(t_ndt), t_kicp=float(t_k9),
            t_kicp_along=float(t_k25),
            t_s=float(t_s), t_f=float(t_f), inl=float(inl), rms=float(rms))
    rows.append(rec)
    o = rec["off2.0"]
    print(f"  {n_+1}/{len(proto_idx)} j={j} tk={tk:.0f} v={sp:.1f} base={base:.3f} "
          f"sc={int(bool(T_sc is not None))}({sc_pos_err:5.1f}m) | 2m: "
          f"pure {o['pure']:.2f} ndt {o['ndt']:.2f} k9 {o['kicp']:.2f} "
          f"k15 {o['kicp_along']:.2f} ours {o['ours']:.2f}", flush=True)
    REP.update(n_ + 1, note=f"帧 {len(rows)} tk={tk:.0f} v={sp:.1f}")

# ---------------------------------------------------------------- 汇总
clean = [r for r in rows if r["base"] < BASE_M]
methods = ["pure", "ndt", "kicp", "kicp_along", "sc_icp", "sc_ours", "ours"]
print("\n" + "=" * 118)
print(f"### 基线对照（干净帧 n={len(clean)} / 全部 n={len(rows)}，fail := e-base>0.10 m）")
print("=" * 118)
summary = {}
for off in OFFS:
    key = f"off{off}"
    line = {"n": len(clean)}
    for m in methods:
        if m in ("sc_icp", "sc_ours"):
            ek = "e_sc_icp" if m == "sc_icp" else "e_sc_ours"
            pairs = [(r[ek], r["base"]) for r in clean]
            fails = [(not np.isfinite(e)) or (e - b > FAIL_M) for e, b in pairs]
            vals = [e for e, _ in pairs if np.isfinite(e)]
        else:
            fails = [r[key][m] - r["base"] > FAIL_M for r in clean]
            vals = [r[key][m] for r in clean]
        line[m] = dict(fail=float(np.mean(fails)),
                       err_med=(float(np.median(vals)) if vals else None),
                       n_ok=int(len(vals)))
    for tm in ("t_pure", "t_ndt", "t_kicp", "t_kicp_along", "t_s", "t_f"):
        line[tm] = float(np.median([r[key][tm] for r in clean]))
    summary[str(off)] = line
    print(f"{off:>4.1f} m | " + " | ".join(f"{m} {100*line[m]['fail']:5.1f}%" for m in methods)
          + f" || ICP {line['t_pure']:4.0f} NDT {line['t_ndt']:4.0f} "
            f"K9 {line['t_kicp']:4.0f} K15 {line['t_kicp_along']:4.0f} "
            f"ours {line['t_s']:3.0f}+{line['t_f']:3.0f} ms")

sc_ok_rate = float(np.mean([r["sc_ok"] for r in clean]))
sc_pos = [r["sc_pos_err"] for r in clean if np.isfinite(r["sc_pos_err"])]
meta = dict(n=len(rows), n_clean=len(clean), methods=methods, sc_ok_rate=sc_ok_rate,
            sc_pos_err_p50=(float(np.percentile(sc_pos, 50)) if sc_pos else None),
            sc_pos_err_p90=(float(np.percentile(sc_pos, 90)) if sc_pos else None),
            sc_lt2m=(float(np.mean([p < 2.0 for p in sc_pos])) if sc_pos else None),
            sc_db=SC_DB, ndt_voxels=int(len(ndt_map.mu_arr)),
            ndt_cfg="res1.0/eig0.50/3dof", k_icp=len(SEEDS_K9),
            k_icp_along=len(SEEDS_ALONG))
if sc_pos:
    print(f"\nSC 检索：成功率 {100*sc_ok_rate:.1f}%（库距离门 <0.45）；命中时位置误差 "
          f"p50 {np.percentile(sc_pos,50):.2f} / p90 {np.percentile(sc_pos,90):.2f} m，"
          f"<2 m 占 {100*np.mean([p<2.0 for p in sc_pos]):.0f}%")

json.dump(dict(rows=rows, summary=summary, **meta), open(OUT, "w"), indent=1)
print(f"\n-> {OUT}")
REP.done(f"{len(rows)} 帧完成")
