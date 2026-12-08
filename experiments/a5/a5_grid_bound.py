#!/usr/bin/env python3
"""分离两个机制：网格步长的【几何下界】 vs 打分核 sigma 的【可达性】。

线上搜索图是 voxel 0.25（map_localizer.py:1057-1061 tree=cKDTree(map_pts)），
本脚本统一用它，不再用 0.50（前几个实验的偏差已更正）。

几何事实（不依赖任何方法）：2D 方格 h 上，任意真值到最近格点的距离
    d_grid ≤ h/√2  （对角最坏）
所以搜索输出的种子离真值至少 ~h/√2。而点对面精配的收敛盆地实测约 1 m
（A3：纯 ICP 在 1.0 m 处 50%、1.5 m 处 0%）。种子偏差超过盆地半径，
精配就回不去了 —— 这是硬下界，与打分核无关。

实验两两分离：
  G1  sigma = max(0.5, h)   -> 格点永远可达，测【纯几何下界】
  G2  sigma = 0.5 固定       -> 叠加上【打分衰减失效】

每个配置：16 帧 × 两个初值偏移(0 m 真值 / 1 m 沿航向)
测量：搜索输出到真值距离 |T_s-Tk|、最终误差 e、失败率。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
# 线上真实搜索图与精配图都是 voxel 0.25
mp25 = ML.voxel_downsample(raw, 0.25)
mn25, _ = ML.estimate_features(mp25, k=10)
tree25 = cKDTree(mp25)
print(f"search+fine tree: vox0.25 = {len(mp25)} 点（与线上一致）", flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]; tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec(); cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]
def pose_at(tk):
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]; return T
def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1]-e)
    return (np.array([c(tk+e) for c in cs_t]) - np.array([c(tk-e) for c in cs_t]))/(2*e)

bg = rosbag.Bag(BAG); allf = []; i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 14 == 0 and i >= 42:
        n, ps = m.width*m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields], "formats": ["<f4"]*len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        allf.append((m.header.stamp.to_sec()-ts_[0], xyz))
    i += 1
bg.close()

frames = []
for tk, xyz in allf:
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk); sp = np.linalg.norm(vv[:2])
    if len(src) < 150 or sp < 2.0:
        continue
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(), max_dist=0.4, iters=30)
    base = float(np.linalg.norm((Tb0 @ np.linalg.inv(Tk))[:3, 3]))
    if base > 0.12:
        continue
    h = vv[:2]/sp
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]), sp=float(sp), base=base))
    if len(frames) >= 16:
        break
print(f"帧 {len(frames)}  base med={np.median([f['base'] for f in frames]):.3f}", flush=True)

NSC = 200
def search(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, sigma):
    """绕位姿自身参数化（已修正），纯网格搜索。"""
    s = srcp[::max(1, len(srcp)//NSC)][:NSC]; M = len(s)
    R0, t0 = T0[:3, :3], T0[:3, 3]
    base = (R0 @ s.T).T
    n = int(np.ceil(rngm/step - 1e-9)); xs = np.arange(-n, n+1)*step
    m = int(np.ceil(yaw_rng/yaw_step - 1e-9)) if yaw_rng > 0 else 0
    yaws = np.arange(-m, m+1)*yaw_step if yaw_rng > 0 else np.array([0.0])
    cands = [(dx, dy, dw) for dx in xs for dy in xs for dw in yaws]; C = len(cands)
    cs = np.cos(np.radians([c[2] for c in cands])); sn = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    x0 = np.tile(base[:, 0], C); y0 = np.tile(base[:, 1], C); z0 = np.tile(base[:, 2], C)
    P = np.empty((C*M, 3))
    P[:, 0] = x0*np.repeat(cs, M) - y0*np.repeat(sn, M) + t0[0] + np.repeat(dxs, M)
    P[:, 1] = x0*np.repeat(sn, M) + y0*np.repeat(cs, M) + t0[1] + np.repeat(dys, M)
    P[:, 2] = z0 + t0[2]
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    T = T0.copy(); T[:3, :3] = ML.rot_z(cands[b][2]) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dxs[b], dys[b], 0.0])
    return T, C, dxs[b], dys[b], cands[b][2]

def one(fr, h, sigma, mag):
    """sigma=None 表示"按步长耦合" sigma_eff=max(0.5, 该级步长)。"""
    h1 = max(h, 4.0)                    # 级 1 步长（复刻 correlative_align）
    s1 = max(0.5, h1) if sigma is None else sigma
    s2 = max(0.5, h) if sigma is None else sigma
    a = np.arctan2(fr["h3"][1], fr["h3"][0])
    T0 = fr["Tk"].copy()
    if mag > 0:
        T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
    t0 = time.perf_counter()
    # recover 窗口的两级结构
    Tc, C1, *_ = search(tree25, fr["src"], T0, 12.0, h1, 5.0, 10.0, s1)
    Ts, C2, dx, dy, dw = search(tree25, fr["src"], Tc, 6.0, h, 5.0, 2.5, s2)
    t_s = (time.perf_counter()-t0)*1000
    d_seed = float(np.linalg.norm((Ts @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    return dict(e=e, d_seed=d_seed, t=t_s, cand=C1+C2, inl=inl, rms=rms)

HS = [0.25, 0.5, 1.0, 1.5, 2.0]
print("\n" + "="*108)
print("### G1: sigma = max(0.5, h)  —— 格点永远可达，测【纯几何下界】")
print("="*108)
print(f"{'h':>5s} {'off':>5s} {'d_seed_med':>10s} {'d_seed_p90':>10s} {'h/√2':>6s} "
      f"{'fail':>6s} {'e_med':>7s} {'e_p90':>7s} {'t_ms':>6s}")
g1 = {}
for h in HS:
    for mag in (0.0, 1.0):
        rows = [one(fr, h, None, mag) for fr in frames]     # sigma=None -> max(0.5,h)
        fail = np.mean([(x["e"]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
        ds = np.median([x["d_seed"] for x in rows]); dsp = np.percentile([x["d_seed"] for x in rows], 90)
        em = np.median([x["e"] for x in rows]); ep = np.percentile([x["e"] for x in rows], 90)
        ts = np.median([x["t"] for x in rows])
        g1[f"{h}_{mag}"] = dict(fail=float(fail), d_seed=float(ds), d_seed_p90=float(dsp),
                                e_med=float(em), e_p90=float(ep), t_ms=float(ts))
        print(f"{h:5.2f} {mag:5.1f} {ds:10.3f} {dsp:10.3f} {h/np.sqrt(2):6.2f} "
              f"{fail*100:5.0f}% {em:7.3f} {ep:7.3f} {ts:6.1f}")

print("\n" + "="*108)
print("### G2: sigma = 0.5 固定（线上现状）—— 叠加【打分衰减失效】")
print("="*108)
print(f"{'h':>5s} {'off':>5s} {'d_seed_med':>10s} {'fail':>6s} {'e_med':>7s} {'e_p90':>7s} {'t_ms':>6s}")
g2 = {}
for h in HS:
    for mag in (0.0, 1.0):
        rows = [one(fr, h, 0.5, mag) for fr in frames]
        fail = np.mean([(x["e"]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
        ds = np.median([x["d_seed"] for x in rows])
        em = np.median([x["e"] for x in rows]); ep = np.percentile([x["e"] for x in rows], 90)
        ts = np.median([x["t"] for x in rows])
        g2[f"{h}_{mag}"] = dict(fail=float(fail), d_seed=float(ds), e_med=float(em),
                                e_p90=float(ep), t_ms=float(ts))
        print(f"{h:5.2f} {mag:5.1f} {ds:10.3f} {fail*100:5.0f}% {em:7.3f} {ep:7.3f} {ts:6.1f}")

json.dump(dict(g1=g1, g2=g2, n_frames=len(frames)), open("experiments/a5/a5_grid_bound.json", "w"), indent=1)
print("\n-> experiments/a5/a5_grid_bound.json")
