#!/usr/bin/env python3
"""A5 复核 2（修正版）：
  (1) 部件消融 n=144，按帧聚类 bootstrap 给 CI
  (2) 残余失败完整分解：dx/dy/dz + along/lat/yaw（不再丢 dyaw，不再只看水平）
      —— 上一版发现"err=5m 但 along≈lat≈0"，提示误差可能在 z，必须查清
  (3) 混叠诊断：比较失败位姿与真值位姿的距离场分数
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

rng = np.random.default_rng(20261208)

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
    tk = np.clip(tk, e, tr[-1]-e)
    return (np.array([c(tk+e) for c in cs_t]) - np.array([c(tk-e) for c in cs_t]))/(2*e)

bg = rosbag.Bag(BAG); allf = []; i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 11 == 0 and i >= 33:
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
    if len(src) < 150 or sp < 1.0:
        continue
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(), max_dist=0.4, iters=30)
    d0 = (Tb0 @ np.linalg.inv(Tk))[:3, 3]
    base = float(np.linalg.norm(d0))
    if base > 0.12:
        continue
    h = vv[:2]/sp
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]),
                       sp=float(sp), base=base, base_z=float(d0[2])))
    if len(frames) >= 12:
        break
print(f"选定 {len(frames)} 帧；base_z med={np.median([f['base_z'] for f in frames]):.4f}", flush=True)

NS_PER_FRAME = 12
SAMPLES = []
for fi in range(len(frames)):
    for k in range(NS_PER_FRAME):
        SAMPLES.append(dict(fi=fi, mag=float(rng.uniform(1.0, 2.5)),
                            dth=float(rng.uniform(-180, 180)),
                            dyaw=float(rng.uniform(-8, 8))))
print(f"样本 {len(SAMPLES)}", flush=True)

def make_T0(fr, smp):
    a = np.arctan2(fr["h3"][1], fr["h3"][0]) + np.radians(smp["dth"])
    T0 = fr["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*smp["mag"]
    Rz = np.eye(3); a2 = np.radians(smp["dyaw"])
    Rz[:2, :2] = [[np.cos(a2), -np.sin(a2)], [np.sin(a2), np.cos(a2)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    return T0

NSC = 200
def search(tree, src, T0, rngm, step, yaw_rng, yaw_step, sigma=0.5):
    s = src[::max(1, len(src)//NSC)][:NSC]; M = len(s)
    p0 = (T0[:3, :3] @ s.T).T + T0[:3, 3]
    xs = np.arange(-rngm, rngm+1e-9, step)
    yaws = np.arange(-yaw_rng, yaw_rng+1e-9, yaw_step) if yaw_rng > 0 else np.array([0.0])
    cands = [(dx, dy, dw) for dx in xs for dy in xs for dw in yaws]; C = len(cands)
    cs = np.cos(np.radians([c[2] for c in cands])); sn = np.sin(np.radians([c[2] for c in cands]))
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    x0 = np.tile(p0[:, 0], C); y0 = np.tile(p0[:, 1], C); z0 = np.tile(p0[:, 2], C)
    cx = np.repeat(cs, M); sx = np.repeat(sn, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M)
    P = np.empty((C*M, 3))
    P[:, 0] = x0*cx - y0*sx + ddx; P[:, 1] = x0*sx + y0*cx + ddy; P[:, 2] = z0
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    return dxs[b], dys[b], cands[b][2], float(sc[b]), s

def score_at(tree, s, T, sigma=0.5):
    d, _ = tree.query(ML.transform_pts(T, s), workers=-1)
    return float(np.exp(-(d*d)/(sigma*sigma)).sum())

def decompose(Tf, Tk, h2):
    dT = Tf @ np.linalg.inv(Tk)
    dp = dT[:3, 3]
    along = float(dp[:2] @ h2)
    lat = float(-dp[0]*h2[1] + dp[1]*h2[0])
    yaw = float(np.degrees(np.arctan2(dT[1, 0], dT[0, 0])))
    droll = float(np.degrees(np.arctan2(dT[2, 1], dT[2, 2])))
    dpitch = float(np.degrees(-np.arcsin(np.clip(dT[2, 0], -1, 1))))
    return dict(dx=float(dp[0]), dy=float(dp[1]), dz=float(dp[2]),
                along=along, lat=lat, yaw=yaw, roll=droll, pitch=dpitch,
                e=float(np.linalg.norm(dp)),
                e_h=float(np.hypot(dp[0], dp[1])))

def run(mode, smp):
    fr = frames[smp["fi"]]; src = fr["src"]
    T0 = make_T0(fr, smp)
    if mode == "pure":
        Ts = T0.copy()
    elif mode == "fine_only":
        dx, dy, dw, _, _ = search(tree50, src, T0, 1.0, 0.25, 3.0, 1.5)
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    elif mode == "coarse_only":
        dx, dy, dw, _, _ = search(tree50, src, T0, 3.0, 1.0, 6.0, 3.0)
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    else:
        dx, dy, dw, _, _ = search(tree50, src, T0, 3.0, 1.0, 6.0, 3.0)
        Tb = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
        dx, dy, dw, _, _ = search(tree50, src, Tb, 1.0, 0.25, 3.0, 1.5)
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), Tb)
    Tf, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    dec = decompose(Tf, fr["Tk"], fr["h3"][:2])
    dec.update(fi=smp["fi"], mag=smp["mag"], dth=smp["dth"],
               ok=bool(dec["e"] - fr["base"] <= 0.10), base=fr["base"],
               inl=float(inl), rms=float(rms), Tf=Tf)
    return dec

MODES = ["pure", "fine_only", "coarse_only", "full"]
res = {m: [] for m in MODES}
print("\n跑 144 样本 × 4 配置 ...", flush=True)
for si, smp in enumerate(SAMPLES):
    for m in MODES:
        res[m].append(run(m, smp))
    if (si+1) % 36 == 0:
        print(f"  {si+1}/{len(SAMPLES)}", flush=True)

print("\n" + "="*96)
print("### 1. 部件消融（n=144，按帧聚类 bootstrap）")
print("="*96)
def cluster_boot(rows, B=2000):
    by = {}
    for r_ in rows:
        by.setdefault(r_["fi"], []).append(not r_["ok"])
    keys = list(by.keys())
    point = np.mean([np.mean(by[k]) for k in keys])
    bs = []
    for _ in range(B):
        kk = rng.choice(keys, size=len(keys), replace=True)
        vals = []
        for k in kk: vals.extend(by[k])
        bs.append(np.mean(vals))
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

for m in MODES:
    p, lo, hi = cluster_boot(res[m])
    em = np.median([r_["e"] for r_ in res[m]])
    print(f"  {m:12s} 失败={p*100:5.1f}%  聚类95%CI=[{lo*100:4.1f}%,{hi*100:4.1f}%]  e_med={em:6.3f}m")

full_ok = np.array([r_["ok"] for r_ in res["full"]])
print("\n### 配对（同批样本）")
for m in ("pure", "fine_only", "coarse_only"):
    mo = np.array([r_["ok"] for r_ in res[m]])
    print(f"  full vs {m:12s}: 只有full对={(full_ok&~mo).sum():3d}  只有{m}对={(~full_ok&mo).sum():3d}  都对={(full_ok&mo).sum():3d}  都错={(~full_ok&~mo).sum():3d}")

print("\n" + "="*96)
print("### 2. 失败误差的完整分解（full，失败样本）")
print("="*96)
fails = [r_ for r_ in res["full"] if not r_["ok"]]
print(f"失败 {len(fails)}/{len(res['full'])}")
print(f"{'err':>6s} {'e_h':>6s} {'dx':>7s} {'dy':>7s} {'dz':>7s} {'along':>7s} {'lat':>7s} {'yaw':>6s} {'roll':>6s} {'pitch':>6s} {'inl':>5s} {'rms':>6s}")
for r_ in sorted(fails, key=lambda z: -abs(z["dz"]))[:30]:
    print(f"{r_['e']:6.2f} {r_['e_h']:6.2f} {r_['dx']:+7.2f} {r_['dy']:+7.2f} {r_['dz']:+7.2f} "
          f"{r_['along']:+7.2f} {r_['lat']:+7.2f} {r_['yaw']:+6.2f} {r_['roll']:+6.2f} {r_['pitch']:+6.2f} "
          f"{r_['inl']:5.2f} {r_['rms']:6.3f}")

if fails:
    for k in ("dz", "e_h", "yaw", "roll", "pitch"):
        v = np.abs([r_[k] for r_ in fails])
        print(f"  失败 |{k}|: med={np.median(v):7.3f}  p90={np.percentile(v,90):7.3f}  max={v.max():7.3f}")
    nz = sum(1 for r_ in fails if abs(r_["dz"]) > abs(r_["e_h"]))
    print(f"  -> z 分量主导的失败: {nz}/{len(fails)}")

print("\n### 成功样本的同项（对照）")
oks = [r_ for r_ in res["full"] if r_["ok"]]
for k in ("dz", "e_h", "yaw"):
    v = np.abs([r_[k] for r_ in oks])
    print(f"  成功 |{k}|: med={np.median(v):7.4f}  p90={np.percentile(v,90):7.4f}")

print("\n" + "="*96)
print("### 3. 混叠诊断：score(失败位姿) vs score(真值位姿)（同一批打分点）")
print("="*96)
rows_diag = []
for r_ in fails:
    fr = frames[r_["fi"]]
    s = fr["src"][::max(1, len(fr["src"])//NSC)][:NSC]
    s_ali = score_at(tree50, s, r_["Tf"])
    s_true = score_at(tree50, s, fr["Tk"])
    rows_diag.append(dict(fi=r_["fi"], e=r_["e"], dz=r_["dz"], e_h=r_["e_h"],
                          s_ali=s_ali, s_true=s_true))
n_amb = sum(1 for x in rows_diag if x["s_ali"] >= x["s_true"])
print(f"  真歧义(score_ali >= score_true): {n_amb}/{len(rows_diag)}")
print(f"  搜索漏掉(score_true > score_ali): {len(rows_diag)-n_amb}/{len(rows_diag)}")
amb = [x for x in rows_diag if x["s_ali"] >= x["s_true"]]
if amb:
    print(f"  真歧义组 |dz| med={np.median([abs(x['dz']) for x in amb]):.2f}  e_h med={np.median([x['e_h'] for x in amb]):.2f}")
leak = [x for x in rows_diag if x["s_ali"] < x["s_true"]]
if leak:
    print(f"  搜索漏组 |dz| med={np.median([abs(x['dz']) for x in leak]):.2f}  e_h med={np.median([x['e_h'] for x in leak]):.2f}")
    print(f"    分数差 (s_true-s_ali) med={np.median([x['s_true']-x['s_ali'] for x in leak]):.1f}")

# 关键：z 偏移在距离场打分里几乎无惩罚吗？测 dz 扫描
print("\n### 4. 距离场对 z 偏移的敏感度（解释 dz 为何能漂这么多）")
fr = frames[0]
s = fr["src"][::max(1, len(fr["src"])//NSC)][:NSC]
print(f"{'dz':>6s} {'score':>8s} {'相对峰值':>9s}")
s0 = score_at(tree50, s, fr["Tk"])
for dz in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
    T = fr["Tk"].copy(); T[2, 3] += dz
    sc = score_at(tree50, s, T)
    print(f"{dz:6.1f} {sc:8.1f} {sc/s0*100:8.1f}%")

json.dump(dict(n_per_frame=NS_PER_FRAME,
               frames=[dict(tk=f["tk"], sp=f["sp"], base=f["base"]) for f in frames],
               res={m: [{k: v for k, v in r_.items() if k != "Tf"} for r_ in res[m]] for m in MODES},
               ambiguity=rows_diag,
               z_sensitivity={str(dz): score_at(tree50, s, np.column_stack([fr["Tk"][:3, :3], fr["Tk"][:3, 3] + np.array([0, 0, dz])])) / s0
                              for dz in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)}),
          open("experiments/a5/a5_verify.json", "w"), indent=1)
print("\n-> experiments/a5/a5_verify.json")
