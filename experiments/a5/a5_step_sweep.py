#!/usr/bin/env python3
"""确定 correlative 搜索的最小可行步长（用线上真实 voxel 0.25 图 + 真实两级结构）。

已确认的两个机制（a5_grid_bound）：
  1. 【格点分辨率下界】种子偏差 ~ h/√2，超过精配盆地(~1m)就救不回来。
     h=1.0 -> 6% 失败；h=1.5 -> 25%；h=2.0 -> 44%。sigma 不是主因。
  2. 【sigma 耦合】sigma=0.5 固定 vs sigma=max(0.5,h)：
     h<=1.0 时有改善（19%->6%, 12%->6%）；h>=1.5 无效（瓶颈是几何）。

线上 correlative_align 在 range_m>8 时级 1 强制 step>=4.0（map_localizer.py:615），
这是最差点。本实验扫【级1步长】与【级2步长】，固定 sigma 耦合，给出成本-精度曲线。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10); tree25 = cKDTree(mp25)
print(f"tree: vox0.25 = {len(mp25)} 点", flush=True)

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
print(f"帧 {len(frames)}", flush=True)

NSC = 200
def search(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, sigma):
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
    return T, C

def two_level(fr, T0, rngm, h1, h2, yaw_rng, yaw_step, yaw_step1):
    t = time.perf_counter()
    Tc, C1 = search(tree25, fr["src"], T0, rngm, h1, yaw_rng, yaw_step1, max(0.5, h1))
    Ts, C2 = search(tree25, fr["src"], Tc, min(6.0, rngm), h2, min(yaw_rng, 10.0), yaw_step, max(0.5, h2))
    t_s = (time.perf_counter()-t)*1000
    Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    return e, t_s, C1+C2, inl, rms

OFFS = [(1.0, 0), (2.0, 0), (3.0, 0), (2.0, 5), (3.0, 10)]

print("\n" + "="*110)
print("### recover 窗口 (±12m, yaw±5°)：扫 (h1, h2)。sigma 自动耦合 = max(0.5, h)")
print("="*110)
print(f"{'h1':>4s} {'h2':>4s} {'cand':>7s} {'t_ms':>6s} | " + " ".join(f"{m:>7.0f}m/{d:.0f}°" for m, d in OFFS))
res = []
for h1, h2 in [(4.0, 1.5), (4.0, 1.0), (4.0, 0.5), (2.0, 1.0), (2.0, 0.5), (1.0, 0.5), (1.0, 0.25)]:
    fails, ts, cand = [], [], 0
    for mag, dyaw0 in OFFS:
        rows = []
        for fr in frames:
            a = np.arctan2(fr["h3"][1], fr["h3"][0])
            T0 = fr["Tk"].copy()
            T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
            Rz = np.eye(3); aa = np.radians(dyaw0)
            Rz[:2, :2] = [[np.cos(aa), -np.sin(aa)], [np.sin(aa), np.cos(aa)]]
            T0[:3, :3] = Rz @ T0[:3, :3]
            rows.append(two_level(fr, T0, 12.0, h1, h2, 5.0, 2.5, 10.0))
        fails.append(np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)]))
        ts.append(np.median([x[1] for x in rows])); cand = rows[0][2]
    res.append(dict(h1=h1, h2=h2, cand=cand, t_ms=float(np.median(ts)), fails=[float(x) for x in fails]))
    print(f"{h1:4.1f} {h2:4.2f} {cand:7d} {np.median(ts):6.0f} | " + " ".join(f"{f*100:6.0f}%" for f in fails))

json.dump(dict(offsets=OFFS, res=res), open("experiments/a5/a5_step_sweep.json", "w"), indent=1)
print("\n-> experiments/a5/a5_step_sweep.json")
