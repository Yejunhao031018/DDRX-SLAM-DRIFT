#!/usr/bin/env python3
"""按【部署真实窗口】测 yaw 参数化修正的收益。

线上三套窗口（map_localizer.py get_param 默认值）：
  跟踪   corr_range=1.0   corr_yaw_range=5.0   step 0.5 / 2.5
  重定位 corr_reloc_range=5.0 corr_reloc_yaw_range=15.0 step 1.0 / 5.0
  找回   recover_range_m=12.0 recover_yaw_range=5.0 step 1.5 / 2.5

延迟位移场景（本论文动机）：初值在速度方向偏 1–5 m，yaw 偏 0–12°。
逐窗口比较 旧(绕世界原点) / 新(绕位姿自身) 参数化。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

rng = np.random.default_rng(7)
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
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]), sp=float(sp), base=base,
                       t0n=float(np.linalg.norm(Tk[:2, 3]))))
    if len(frames) >= 16:
        break
print(f"帧 {len(frames)}；|t0| med={np.median([f['t0n'] for f in frames]):.1f} m；"
      f"v med={np.median([f['sp'] for f in frames]):.1f} m/s", flush=True)

NSC = 200
def search(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, mode, sigma=0.5):
    s = srcp[::max(1, len(srcp)//NSC)][:NSC]; M = len(s)
    R0, t0 = T0[:3, :3], T0[:3, 3]
    base = (R0 @ s.T).T + (t0 if mode == "origin" else 0.0)
    xs = np.arange(-rngm, rngm+1e-9, step)
    yaws = np.arange(-yaw_rng, yaw_rng+1e-9, yaw_step) if yaw_rng > 0 else np.array([0.0])
    cands = [(dx, dy, dw) for dx in xs for dy in xs for dw in yaws]; C = len(cands)
    cs = np.cos(np.radians([c[2] for c in cands])); sn = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    x0 = np.tile(base[:, 0], C); y0 = np.tile(base[:, 1], C); z0 = np.tile(base[:, 2], C)
    cx = np.repeat(cs, M); sx = np.repeat(sn, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M)
    P = np.empty((C*M, 3))
    if mode == "origin":
        P[:, 0] = x0*cx - y0*sx + ddx
        P[:, 1] = x0*sx + y0*cx + ddy
    else:
        P[:, 0] = x0*cx - y0*sx + t0[0] + ddx
        P[:, 1] = x0*sx + y0*cx + t0[1] + ddy
    P[:, 2] = z0 + t0[2]
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    return dxs[b], dys[b], cands[b][2]

def apply_cand(T0, dx, dy, dw, mode):
    if mode == "origin":
        return ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    T = T0.copy(); T[:3, :3] = ML.rot_z(dw) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dx, dy, 0.0]); return T

WINDOWS = {
    "track":  dict(rng=1.0, step=0.5, yaw_rng=5.0,  yaw_step=2.5),
    "reloc":  dict(rng=5.0, step=1.0, yaw_rng=15.0, yaw_step=5.0),
    "recover":dict(rng=12.0, step=1.5, yaw_rng=5.0, yaw_step=2.5),
}

def one(fr, mode, win, mag, dyaw0):
    a = np.arctan2(fr["h3"][1], fr["h3"][0])
    T0 = fr["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
    Rz = np.eye(3); aa = np.radians(dyaw0)
    Rz[:2, :2] = [[np.cos(aa), -np.sin(aa)], [np.sin(aa), np.cos(aa)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    w = WINDOWS[win]
    t0 = time.perf_counter()
    dx, dy, dw = search(tree50, fr["src"], T0, w["rng"], w["step"], w["yaw_rng"], w["yaw_step"], mode)
    Ts = apply_cand(T0, dx, dy, dw, mode)
    t_s = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter()
    Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    t_f = (time.perf_counter()-t0)*1000
    e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    return e, t_s, t_f

for win in ("track", "reloc", "recover"):
    print("\n" + "="*94)
    print(f"### 窗口 {win}: {WINDOWS[win]}")
    print("="*94)
    print(f"{'offset':>6s} {'yaw0':>5s} | {'旧: 失败':>9s} {'err_med':>8s} | {'新: 失败':>9s} {'err_med':>8s} | {'t_s_ms':>7s}")
    out = {}
    for mag, dyaw0 in [(1.0,0),(2.0,0),(3.0,0),(5.0,0),(2.0,5),(3.0,10),(5.0,12)]:
        old = [one(fr, "origin", win, mag, dyaw0) for fr in frames]
        new = [one(fr, "self", win, mag, dyaw0) for fr in frames]
        fo = np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(old, frames)])
        fn = np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(new, frames)])
        eo = np.median([x[0] for x in old]); en = np.median([x[0] for x in new])
        ts = np.median([x[1] for x in new])
        out[f"{mag}_{dyaw0}"] = dict(old_fail=float(fo), new_fail=float(fn),
                                     old_em=float(eo), new_em=float(en), t_s=float(ts))
        print(f"{mag:6.1f} {dyaw0:5.0f} | {fo*100:8.0f}% {eo:8.3f} | {fn*100:8.0f}% {en:8.3f} | {ts:7.1f}")
    json.dump(out, open(f"experiments/a5/a5_win_{win}.json", "w"), indent=1)

print("\n-> experiments/a5/a5_win_{track,reloc,recover}.json")
