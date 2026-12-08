#!/usr/bin/env python3
"""验证 sigma-step 耦合：sigma_eff = max(sigma, k*step)。

线上 correlative_align 的真实两级结构（map_localizer.py:613-624）：
  range_m > 8  ->  级1 step=max(step,4.0)  + 级2 range=min(6,range) step=step_m
  range_m <=8  ->  单级 step=step_m
两级的 sigma 都固定 0.5 —— 级1 的 h/sigma = 8，真解格点得分 ~exp(-32)~0。

本脚本比较三种 sigma 策略在同一条真实 pipeline 上的失败率与耗时：
  fixed   : sigma 恒 0.5（线上现状）
  couple  : sigma_eff = max(0.5, 0.75*step)
  couple1 : sigma_eff = max(0.5, 1.00*step)
三个窗口：track(±1) / reloc(±5) / recover(±12)。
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

NSC = 400
def _search(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, sigma, mode="couple", k=0.75):
    if mode == "couple":
        sigma = max(sigma, k*step)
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
    return T, sigma

def pipeline(fr, T0, rngm, step, yaw_rng, yaw_step, mode, k=0.75):
    t0 = time.perf_counter()
    if rngm > 8.0:      # 复刻 map_localizer.py:613 的两级
        Tc, _ = _search(tree50, fr["src"], T0, rngm, max(step, 4.0), yaw_rng, max(yaw_step, 10.0), 0.5, mode, k)
        Ts, _ = _search(tree50, fr["src"], Tc, min(6.0, rngm), step, min(yaw_rng, 10.0), yaw_step, 0.5, mode, k)
    else:
        Ts, _ = _search(tree50, fr["src"], T0, rngm, step, yaw_rng, yaw_step, 0.5, mode, k)
    t_s = (time.perf_counter()-t0)*1000
    Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
    return e, t_s, inl, rms

WINS = {"track": (1.0, 0.5, 5.0, 2.5), "reloc": (5.0, 1.0, 15.0, 5.0), "recover": (12.0, 1.5, 5.0, 2.5)}
OFFS = [(1.0, 0), (2.0, 0), (3.0, 0), (2.0, 5), (3.0, 10)]

print("\n" + "="*104)
print("### sigma 策略对比（真实两级 pipeline）")
print("="*104)
print(f"{'win':>8s} {'off':>8s} | {'fixed':>13s} | {'couple0.75':>13s} | {'couple1.0':>13s}")
out = {}
for wname, (rngm, step, yr, ys) in WINS.items():
    print(f"-- {wname} (range ±{rngm}, step {step}, yaw ±{yr}/{ys})")
    for mag, dyaw0 in OFFS:
        line = {}
        for mode, k in [("fixed", 0), ("couple", 0.75), ("couple", 1.0)]:
            rows = []
            for fr in frames:
                a = np.arctan2(fr["h3"][1], fr["h3"][0])
                T0 = fr["Tk"].copy()
                T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
                Rz = np.eye(3); aa = np.radians(dyaw0)
                Rz[:2, :2] = [[np.cos(aa), -np.sin(aa)], [np.sin(aa), np.cos(aa)]]
                T0[:3, :3] = Rz @ T0[:3, :3]
                rows.append(pipeline(fr, T0, rngm, step, yr, ys, mode, k))
            fail = np.mean([(x[0]-fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
            em = np.median([x[0] for x in rows])
            ts = np.median([x[1] for x in rows])
            line[("fixed" if mode == "fixed" else f"c{k}")] = (fail, em, ts)
            out.setdefault(wname, {}).setdefault(f"{mag}_{dyaw0}", {})[("fixed" if mode == "fixed" else f"c{k}")] = dict(fail=float(fail), e_med=float(em), t_ms=float(ts))
        f_, c_, d_ = line["fixed"], line["c0.75"], line["c1.0"]
        print(f"{mag:5.1f}/{dyaw0:<2d} | {f_[0]*100:4.0f}% {f_[1]:5.2f} {f_[2]:5.0f}ms | "
              f"{c_[0]*100:4.0f}% {c_[1]:5.2f} {c_[2]:5.0f}ms | {d_[0]*100:4.0f}% {d_[1]:5.2f} {d_[2]:5.0f}ms")

json.dump(out, open("experiments/a5/a5_sigma_couple.json", "w"), indent=1)
print("\n-> experiments/a5/a5_sigma_couple.json")
