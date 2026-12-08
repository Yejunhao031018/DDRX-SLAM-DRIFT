#!/usr/bin/env python3
"""判别失败性质：搜索漏解（s_found < s_true）vs 几何歧义（s_found ≈ s_true）。

对每个失败样本，在【同一 sigma、同一距离场】下比较：
  s_true  = 真值位姿 Tk 的分数
  s_found = 搜索输出种子的分数
若 s_found < s_true  -> 搜索网格没覆盖真解（方法/参数缺陷，可修）
若 s_found >= s_true -> 搜索已经找到最高峰，但那个峰就是错的（几何歧义，不可修）

同时给出 "最优可达误差"：在 h=0.25 细网格上找到的全局最优峰对应的位姿误差。
这告诉我们"如果搜索完美，最好能做到多少"，从而把方法误差与几何下界分开。
"""
import numpy as np, os, sys, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10); tree25 = cKDTree(mp25)
print(f"vox0.25={len(mp25)}", flush=True)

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
def score_grid(srcp, T0, rngm, step, yaw_rng, yaw_step, sigma, tree):
    """返回 (scores (C,), cands, sample_pts)。绕位姿自身参数化。"""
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
    return sc, cands

def cand_T(T0, c):
    T = T0.copy(); T[:3, :3] = ML.rot_z(c[2]) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([c[0], c[1], 0.0]); return T

print("\n" + "="*104)
print("### 失败归因：h=1.5 m（会失败）下，s_found vs s_true；以及 h=0.25 最优可达误差")
print("="*104)
print(f"{'fi':>3s} {'mag':>5s} {'e_found':>7s} {'s_found':>8s} {'s_true':>8s} {'Δs':>7s} "
      f"{'结论':>10s} | {'e_opt(h.25)':>11s}")
rows_out = []
for fi, fr in enumerate(frames):
    for mag in (1.0, 2.0, 3.0):
        a = np.arctan2(fr["h3"][1], fr["h3"][0])
        T0 = fr["Tk"].copy()
        T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*mag
        # h=1.5, sigma=1.0（该格下最好配置）
        sc, cands = score_grid(fr["src"], T0, 12.0, 1.5, 5.0, 2.5, 1.0, tree25)
        b = int(np.argmax(sc))
        Ts = cand_T(T0, cands[b])
        # 直接算 s_true / s_found（同一 sigma）
        st = ML._score_at(fr["src"][::max(1, len(fr["src"])//NSC)][:NSC], tree25, fr["Tk"], 1.0)
        sf = ML._score_at(fr["src"][::max(1, len(fr["src"])//NSC)][:NSC], tree25, Ts, 1.0)
        Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
        e = float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:3, 3]))
        ok = (e - fr["base"]) <= 0.10
        if ok:
            continue
        # h=0.25 细网格：最优可达
        sco, co = score_grid(fr["src"], T0, 12.0, 0.25, 5.0, 2.5, 0.5, tree25)
        bo = int(np.argmax(sco))
        To = cand_T(T0, co[bo])
        Tfo, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, To, max_dist=0.4, iters=30)
        eo = float(np.linalg.norm((Tfo @ np.linalg.inv(fr["Tk"]))[:3, 3]))
        concl = "搜索漏解" if sf < st else "几何歧义"
        rows_out.append(dict(fi=fi, mag=mag, e=e, s_found=sf, s_true=st,
                             e_opt=eo, concl=concl))
        print(f"{fi:3d} {mag:5.1f} {e:7.3f} {sf:8.1f} {st:8.1f} {sf-st:7.1f} {concl:>10s} | {eo:11.3f}")

n_search = sum(1 for x in rows_out if x["concl"] == "搜索漏解")
n_amb = len(rows_out) - n_search
print(f"\n失败样本 {len(rows_out)} 个：搜索漏解 {n_search}，几何歧义 {n_amb}")
if rows_out:
    eo = np.array([x["e_opt"] for x in rows_out])
    print(f"h=0.25 细网格最优可达误差：med={np.median(eo):.3f} p90={np.percentile(eo,90):.3f} "
          f"仍失败={np.mean(eo>0.10)*100:.0f}%")
json.dump(rows_out, open("experiments/a5/a5_fail_attrib.json", "w"), indent=1)
print("-> experiments/a5/a5_fail_attrib.json")
