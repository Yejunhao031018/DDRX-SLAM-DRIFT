#!/usr/bin/env python3
"""A5-z：z 维弱点的量化。

背景（本脚本存在的理由）：
  线上 map_localizer.yaml 是 constrain_3dof: true —— 搜索只搜 (x,y,yaw)，
  精配也只解 (x,y,yaw)，**z 从头到尾被冻结在初值上**。
  而这份数据的轨迹里有真实的陡坡（相邻帧中心差分 |vz| p95 ≈ 6 m/s），
  δ=100 ms 就有 17% 的高速帧 |dz| > 0.4 m。
  所以"z 弱点"不是理论洁癖，是部署配置的盲区。

本脚本回答三件事：
  Z1  纯 z 注入：3-DOF 部署 vs 6-DOF 精配，误差能不能被拉回？
  Z2  z 误差会不会**污染 xy 搜索**（正确 xy + 错误 z 的分数 vs 错误 xy + 正确 z）
  Z3  联合注入 (xy + z)：3-DOF / 3DOF搜+6DOF精 / 加 z 维搜索 三种方案对照

判据沿用相对判据：fail := e3d − base > 0.10 m（e3d 为 3D 平移误差）。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass
        def fail(self, *a, **k): pass

MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
mp50 = ML.voxel_downsample(raw, 0.50); tree50 = cKDTree(mp50)
mp25 = ML.voxel_downsample(raw, 0.25); mn25, _ = ML.estimate_features(mp25, k=10); tree25 = cKDTree(mp25)
print(f"map: vox0.50={len(mp50)} vox0.25={len(mp25)}", flush=True)

r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]; tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec(); cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]


def pose_at(tk):
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]; return T


def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1] - e)
    return (np.array([c(tk + e) for c in cs_t]) - np.array([c(tk - e) for c in cs_t])) / (2 * e)


bg = rosbag.Bag(BAG); allf = []; i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 30 == 0 and i >= 30:
        n, ps = m.width * m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields], "formats": ["<f4"] * len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        allf.append((m.header.stamp.to_sec() - ts_[0], xyz))
    i += 1
bg.close()

frames = []
for tk, xyz in allf:
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk); sp = np.linalg.norm(vv[:2])
    if len(src) < 150:
        continue
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(), max_dist=0.4, iters=30)
    base = float(np.linalg.norm((Tb0 @ np.linalg.inv(Tk))[:3, 3]))
    if base > 0.12:
        continue
    h = vv[:2] / max(sp, 1e-9)
    frames.append(dict(tk=float(tk), src=src, Tk=Tk,
                       h3=np.array([h[0], h[1], 0.0]), sp=float(sp),
                       vz=float(vv[2]), base=base))
print(f"帧 {len(frames)}  base med={np.median([f['base'] for f in frames]):.3f}", flush=True)

# ---------- 搜索（绕位姿自身，与线上一致） ----------
NSC = 200


def search_xy(tree, src, T0, rng, step, yaw_rng, yaw_step, sigma=0.5, z_range=0.0, z_step=0.5):
    """(dx, dy, dyaw) 搜索；z_range>0 时加 dz 一维。"""
    s = src[::max(1, len(src) // NSC)][:NSC]; M = len(s)
    sigma = max(sigma, 1.5 * step)
    p0 = (T0[:3, :3] @ s.T).T; t0 = T0[:3, 3]
    xs = ML._sym_axis(rng, step)
    yaws = ML._sym_axis(yaw_rng, yaw_step) if yaw_rng > 0 else np.array([0.0])
    zs = ML._sym_axis(z_range, z_step) if z_range > 0 else np.array([0.0])
    cands = [(dx, dy, dw, dz) for dx in xs for dy in xs for dw in yaws for dz in zs]
    C = len(cands)
    cs = np.cos(np.radians([c[2] for c in cands])); sn = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands]); dzs = np.array([c[3] for c in cands])
    x0 = np.tile(p0[:, 0], C); y0 = np.tile(p0[:, 1], C); z0 = np.tile(p0[:, 2], C)
    cx = np.repeat(cs, M); sx = np.repeat(sn, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M); ddz = np.repeat(dzs, M)
    P = np.empty((C * M, 3))
    P[:, 0] = x0 * cx - y0 * sx + t0[0] + ddx
    P[:, 1] = x0 * sx + y0 * cx + t0[1] + ddy
    P[:, 2] = z0 + t0[2] + ddz
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d * d) / (sigma * sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    return cands[b], float(sc[b]), C


def apply(T0, cand):
    dx, dy, dyaw, dz = cand
    T = T0.copy(); T[:3, :3] = ML.rot_z(dyaw) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dx, dy, dz]); return T


def t_err(Ta, Tb):
    return float(np.linalg.norm((Ta @ np.linalg.inv(Tb))[:3, 3]))


def dof_sel(kind):
    return (2, 3, 4) if kind == "3dof" else None


# ---------- Z1: 纯 z 注入 ----------
# ---------- Z3: 联合注入 ----------
Z_MAGS = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
XY_MAGS = [0.0, 1.0, 2.0, 3.0]
NFR = len(frames)

print("\n" + "=" * 100)
print("### Z1  纯 z 注入（xy=0）：3-DOF 冻结 z  vs  精配放开 z")
print("=" * 100)
print(f"{'dz':>6s} {'方案':>22s} {'fail':>6s} {'e3d_med':>8s} {'e_xy_med':>9s} {'dz_res':>8s} {'rms':>7s}")
z1 = {}
for dz in Z_MAGS:
    for tag in ("3dof", "fine6dof"):
        rows = []
        for fr in frames:
            T0 = fr["Tk"].copy(); T0[2, 3] += dz
            # 搜索固定 3-DOF（线上就是只搜 xy），z 不搜
            cand, sc, C = search_xy(tree50, fr["src"], T0, 1.0, 0.5, 3.0, 1.5)
            Ts = apply(T0, cand)
            Tf, inl, rms = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts,
                                             max_dist=0.4, iters=30, dof=dof_sel(tag))
            rows.append(dict(e=t_err(Tf, fr["Tk"]),
                             e_xy=float(np.linalg.norm((Tf @ np.linalg.inv(fr["Tk"]))[:2, 3])),
                             dz_res=float(Tf[2, 3] - fr["Tk"][2, 3]), rms=rms, inl=inl))
        fail = np.mean([(x["e"] - fr["base"]) > 0.10 for x, fr in zip(rows, frames)])
        z1[f"{dz}_{tag}"] = dict(fail=float(fail),
                                 e_med=float(np.median([x["e"] for x in rows])),
                                 e_xy_med=float(np.median([x["e_xy"] for x in rows])),
                                 dz_res_med=float(np.median([abs(x["dz_res"]) for x in rows])),
                                 rms_med=float(np.median([x["rms"] for x in rows])))
        v = z1[f"{dz}_{tag}"]
        print(f"{dz:6.2f} {tag:>22s} {v['fail']*100:5.0f}% {v['e_med']:8.3f} "
              f"{v['e_xy_med']:9.3f} {v['dz_res_med']:8.3f} {v['rms_med']:7.4f}")

# ---------- Z2: z 误差是否污染 xy 搜索 ----------
print("\n" + "=" * 100)
print("### Z2  分数地形：正确 xy + 错误 z  vs  错误 xy + 正确 z")
print("        （如果前者分数更高，说明 z 错误会把 xy 搜索带偏）")
print("=" * 100)
print(f"{'dz':>6s} {'score@(xy真,z错)':>18s} {'score@(xy错,z真)':>18s} {'谁高':>10s}")
z2 = {}
for dz in [0.5, 1.0, 2.0, 3.0]:
    s_zerr, s_xyerr = [], []
    for fr in frames:
        s = fr["src"][::max(1, len(fr["src"]) // NSC)][:NSC]
        # xy 正确、z 错 dz
        T = fr["Tk"].copy(); T[2, 3] += dz
        p = (T[:3, :3] @ s.T).T + T[:3, 3]
        d, _ = tree50.query(p); s_zerr.append(float(np.exp(-(d * d) / 0.25).sum()))
        # xy 错 1m、z 正确
        T = fr["Tk"].copy(); T[:2, 3] += np.array([1.0, 0.0])
        p = (T[:3, :3] @ s.T).T + T[:3, 3]
        d, _ = tree50.query(p); s_xyerr.append(float(np.exp(-(d * d) / 0.25).sum()))
    a, b = float(np.median(s_zerr)), float(np.median(s_xyerr))
    z2[f"{dz}"] = dict(z_err=a, xy_err=b)
    print(f"{dz:6.2f} {a:18.0f} {b:18.0f} {'z错更高' if a > b else 'xy错更高':>10s}")

# ---------- Z3: 联合注入 ----------
print("\n" + "=" * 100)
print("### Z3  联合注入 (xy, z)：三种方案")
print("   A  搜 xy / 精配 3-DOF   （当前线上配置）")
print("   B  搜 xy / 精配 6-DOF   （放开精配 z）")
print("   C  搜 xy+z / 精配 6-DOF （搜索也加 z 维，z 范围 ±2m / 0.5m）")
print("=" * 100)
print(f"{'xy':>4s} {'z':>5s} {'A fail':>8s} {'B fail':>8s} {'C fail':>8s} "
      f"{'A e3d':>8s} {'B e3d':>8s} {'C e3d':>8s} {'C t':>7s}")
z3 = {}
for xym in XY_MAGS:
    for dz in [0.0, 1.0, 2.0]:
        acc = {k: [] for k in "ABC"}; tf = []
        for fr in frames:
            T0 = fr["Tk"].copy()
            if xym > 0:
                T0[:3, 3] += np.array([fr["h3"][0], fr["h3"][1], 0.0]) * xym
            T0[2, 3] += dz
            # A
            cA, _, _ = search_xy(tree50, fr["src"], T0, 1.0, 0.5, 3.0, 1.5)
            TA, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, apply(T0, cA),
                                         max_dist=0.4, iters=30, dof=(2, 3, 4))
            acc["A"].append(t_err(TA, fr["Tk"]))
            # B
            TB, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, apply(T0, cA),
                                         max_dist=0.4, iters=30, dof=None)
            acc["B"].append(t_err(TB, fr["Tk"]))
            # C
            t0 = time.perf_counter()
            cC, _, _ = search_xy(tree50, fr["src"], T0, 1.0, 0.5, 3.0, 1.5, z_range=2.0, z_step=0.5)
            TC, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, apply(T0, cC),
                                         max_dist=0.4, iters=30, dof=None)
            tf.append((time.perf_counter() - t0) * 1000)
            acc["C"].append(t_err(TC, fr["Tk"]))
        base = np.array([f["base"] for f in frames])
        row = {}
        for k in "ABC":
            row[k] = float(np.mean(np.array(acc[k]) - base > 0.10))
            row[k + "_e"] = float(np.median(acc[k]))
        row["C_t"] = float(np.median(tf))
        z3[f"{xym}_{dz}"] = row
        print(f"{xym:4.1f} {dz:5.1f} {row['A']*100:7.0f}% {row['B']*100:7.0f}% {row['C']*100:7.0f}% "
              f"{row['A_e']:8.3f} {row['B_e']:8.3f} {row['C_e']:8.3f} {row['C_t']:7.1f}")

json.dump(dict(z1=z1, z2=z2, z3=z3, n_frames=NFR,
               frames=[dict(tk=f["tk"], sp=f["sp"], vz=f["vz"], base=f["base"]) for f in frames]),
          open("experiments/a5/a5_z.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z.json")
