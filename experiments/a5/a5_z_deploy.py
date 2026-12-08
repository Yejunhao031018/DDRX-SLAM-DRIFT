#!/usr/bin/env python3
"""A5-z 续：决策实验。找到一个既能修 z、又不在 xy 大偏移时退化的配置。

背景：a5_z.py 的 Z3 显示
  A  搜xy / 精配3DOF      z 偏移全错，xy 干净
  B  搜xy / 精配6DOF      z 能修，但 xy 2-3m 时反而比 A 差（多出的 roll/pitch 自由度让精配跑偏）
  C  搜xy+z / 精配6DOF    z 修得最好，同样继承 B 的 xy 退化

地面车的物理约束：z 平移该自由（要爬坡），但 roll/pitch 不该自由（车不会侧翻）。
所以测：
  D  搜xy+z / 精配 (yaw + xyz平移) = dof(2,3,4,5)   —— 不加 roll/pitch
  E  搜xy   / 精配 (yaw + xyz平移) = dof(2,3,4,5)   —— 只放开精配 z，不搜
  F  搜xy+z / 精配 3DOF                              —— 搜出 z 后锁死，只让 xy/yaw 精调

判据 fail := e3d − base > 0.10 m。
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
    frames.append(dict(tk=float(tk), src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]),
                       sp=float(sp), vz=float(vv[2]), base=base))
print(f"帧 {len(frames)}", flush=True)


NSC = 200


def search_xy(tree, src, T0, rng, step, yaw_rng, yaw_step, sigma=0.5, z_range=0.0, z_step=0.5):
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
    P = np.empty((C * M, 3))
    P[:, 0] = x0 * cx - y0 * sx + t0[0] + np.repeat(dxs, M)
    P[:, 1] = x0 * sx + y0 * cx + t0[1] + np.repeat(dys, M)
    P[:, 2] = z0 + t0[2] + np.repeat(dzs, M)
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


DOF3 = (2, 3, 4)
DOF4 = (2, 3, 4, 5)          # yaw + xyz 平移，不含 roll/pitch
DOF6 = None

# 名字 -> (搜索是否带 z, 精配 dof)
CFG = {
    "A 搜xy/精3DOF": (False, DOF3),
    "D 搜xy+z/精4DOF": (True, DOF4),
    "E 搜xy/精4DOF": (False, DOF4),
    "F 搜xy+z/精3DOF": (True, DOF3),
}

XY_MAGS = [0.0, 1.0, 2.0, 3.0]
ZS = [0.0, 1.0, 2.0]

print("\n" + "=" * 118)
print("### 部署配置对照（fail := e3d - base > 0.10 m）")
print("=" * 118)
hdr = f"{'xy':>4s} {'z':>4s}"
for nm in CFG: hdr += f" {nm:>20s}"
hdr += f" {'t(D)':>7s}"
print(hdr)
res = {}
for xym in XY_MAGS:
    for dz in ZS:
        acc = {nm: [] for nm in CFG}; tD = []
        for fr in frames:
            T0 = fr["Tk"].copy()
            if xym > 0:
                T0[:3, 3] += np.array([fr["h3"][0], fr["h3"][1], 0.0]) * xym
            T0[2, 3] += dz
            for nm, (usez, dof) in CFG.items():
                t0 = time.perf_counter()
                c, _, _ = search_xy(tree50, fr["src"], T0, 1.0, 0.5, 3.0, 1.5,
                                    z_range=2.0 if usez else 0.0, z_step=0.5)
                Tf, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, apply(T0, c),
                                             max_dist=0.4, iters=30, dof=dof)
                if nm.startswith("D"):
                    tD.append((time.perf_counter() - t0) * 1000)
                acc[nm].append(t_err(Tf, fr["Tk"]))
        base = np.array([f["base"] for f in frames])
        row = {nm: float(np.mean(np.array(acc[nm]) - base > 0.10)) for nm in CFG}
        emed = {nm: float(np.median(acc[nm])) for nm in CFG}
        res[f"{xym}_{dz}"] = dict(fail=row, e_med=emed, t_D=float(np.median(tD)))
        line = f"{xym:4.1f} {dz:4.1f}"
        for nm in CFG: line += f" {row[nm]*100:17.0f}%"
        line += f" {np.median(tD):7.1f}"
        print(line, flush=True)

print("\n### 误差中位（e3d, m）")
print(f"{'xy':>4s} {'z':>4s}" + "".join(f" {nm:>20s}" for nm in CFG))
for k, v in res.items():
    xym, dz = k.split("_")
    print(f"{float(xym):4.1f} {float(dz):4.1f}" + "".join(f" {v['e_med'][nm]:20.3f}" for nm in CFG))

json.dump(dict(res=res, cfgs=list(CFG)), open("experiments/a5/a5_z_deploy.json", "w"), indent=1)
print("\n-> experiments/a5/a5_z_deploy.json")
