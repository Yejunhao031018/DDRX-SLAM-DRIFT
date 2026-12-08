#!/usr/bin/env python3
"""验证：距离场打分的网格步长必须与 sigma 匹配（step ≲ sigma）。

发现（a5_deploy_windows）：recover 窗口（range 12 m / step 1.5 m / sigma 0.5 m）
即使修正 yaw 参数化后，1 m 偏移仍有 44% 失败，而 track 窗口（step 0.5）只有 6%。

假说：打分是 sum_i exp(-d_i^2 / sigma^2)。网格步长 h 时，真解落在格点中间
最坏距离 h/2·sqrt(2)~h，若 h=1.5、sigma=0.5，则 exp(-(1.5/0.5)^2)=exp(-9)=1e-4，
真解附近的格点得分几乎为 0，而远处结构可能幸好在格点上 -> 选错峰。

实验：固定 recover 窗口范围 (±12 m) 与 yaw 范围，扫描 (step, sigma)，
测失败率 + 全程耗时。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

rng = np.random.default_rng(11)
MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50); tree50 = cKDTree(mp50)
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10); tree25 = cKDTree(mp25)
print(f"map vox0.50={len(mp50)} vox0.25={len(mp25)}", flush=True)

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
def search_self(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, sigma, nsc=NSC):
    s = srcp[::max(1, len(srcp)//nsc)][:nsc]; M = len(s)
    R0, t0 = T0[:3, :3], T0[:3, 3]
    base = (R0 @ s.T).T
    n = int(np.ceil(rngm/step - 1e-9))
    xs = np.arange(-n, n+1)*step
    m = int(np.ceil(yaw_rng/yaw_step - 1e-9)) if yaw_rng > 0 else 0
    yaws = np.arange(-m, m+1)*yaw_step if yaw_rng > 0 else np.array([0.0])
    cands = [(dx, dy, dw) for dx in xs for dy in xs for dw in yaws]; C = len(cands)
    cs = np.cos(np.radians([c[2] for c in cands])); sn = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    x0 = np.tile(base[:, 0], C); y0 = np.tile(base[:, 1], C); z0 = np.tile(base[:, 2], C)
    cx = np.repeat(cs, M); sx = np.repeat(sn, M)
    P = np.empty((C*M, 3))
    P[:, 0] = x0*cx - y0*sx + t0[0] + np.repeat(dxs, M)
    P[:, 1] = x0*sx + y0*cx + t0[1] + np.repeat(dys, M)
    P[:, 2] = z0 + t0[2]
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    T = T0.copy(); T[:3, :3] = ML.rot_z(cands[b][2]) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dxs[b], dys[b], 0.0])
    return T, C

def one(fr, rngm, step, yaw_rng, yaw_step, sigma, mag, dyaw0):
    a = np.arctan2(fr["h3"][1], fr["h3"][0])
    T0 = fr["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
    Rz = np.eye(3); aa = np.radians(dyaw0)
    Rz[:2, :2] = [[np.cos(aa), -np.sin(aa)], [np.sin(aa), np.cos(aa)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    t0 = time.perf_counter()
    Ts, C = search_self(tree50, fr["src"], T0, rngm, step, yaw_rng, yaw_step, sigma)
    t_s = (time.perf_counter()-t0)*1000
    Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    return e, t_s, C, inl, rms

print("\n" + "="*104)
print("### recover 窗口（±12 m, yaw ±5°）下 (step, sigma) 扫描，偏移固定 1.0 m / yaw0=0")
print("="*104)
print(f"{'step':>5s} {'sigma':>6s} {'cand':>7s} {'fail':>6s} {'e_med':>7s} {'e_p90':>7s} {'t_ms':>7s} {'inl':>5s}")
res = []
for step, sigma in [(1.5, 0.5), (1.0, 0.5), (0.5, 0.5), (1.5, 1.0), (1.0, 1.0), (1.5, 2.0)]:
    rows = [one(fr, 12.0, step, 5.0, 2.5, sigma, 1.0, 0.0) for fr in frames]
    fail = np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
    em = np.median([x[0] for x in rows]); ep = np.percentile([x[0] for x in rows], 90)
    ts = np.median([x[1] for x in rows]); inl = np.median([x[3] for x in rows])
    res.append(dict(step=step, sigma=sigma, cand=int(rows[0][2]), fail=float(fail),
                    e_med=float(em), e_p90=float(ep), t_ms=float(ts), inl=float(inl)))
    print(f"{step:5.1f} {sigma:6.1f} {rows[0][2]:7d} {fail*100:5.0f}% {em:7.3f} {ep:7.3f} {ts:7.1f} {inl:5.2f}")

print("\n### 同样扫描用在 track 窗口（±1 m）与 reloc 窗口（±5 m），偏移 1.0 m")
for rngm, lbl in [(1.0, "track"), (5.0, "reloc")]:
    print(f"-- {lbl} (±{rngm} m)")
    for step, sigma in [(0.5, 0.5), (1.0, 0.5), (1.0, 1.0)]:
        rows = [one(fr, rngm, step, 5.0 if lbl == "track" else 15.0, 2.5, sigma, 1.0, 0.0) for fr in frames]
        fail = np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
        print(f"   step={step:.1f} sigma={sigma:.1f} cand={rows[0][2]:6d} fail={fail*100:3.0f}% "
              f"e_med={np.median([x[0] for x in rows]):.3f} t={np.median([x[1] for x in rows]):.1f}ms")

json.dump(res, open("experiments/a5/a5_step_sigma.json", "w"), indent=1)
print("\n-> experiments/a5/a5_step_sigma.json")
