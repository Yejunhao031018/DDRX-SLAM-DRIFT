#!/usr/bin/env python3
"""A5 关键修正：搜索空间的 yaw 参数化 —— 绕【世界原点】vs 绕【位姿自身】。

发现（a5_verify2）：27/144 失败样本模式高度一致（yaw≈-2.5°，横向≈+2m，
真值位姿的距离场分数反而更高 20 分）。机制假说：

  旧参数化 T_cand = compose(rot_z(dyaw), [dx,dy,0], T0)
  => t_cand = Rz(dyaw) @ t0 + [dx,dy,0]
  旋转是绕世界原点做的，需要平移补偿 (I-Rz)@t0。
  当 |t0| 数十米、dyaw=8° 时，|(I-Rz)t0| = 2|t0|sin(4°) ≈ 0.14|t0| 可达数米，
  **超出 ±3m 网格** -> 搜索只能选"少转一点 + 横向偏 2m"的折中解。

  新参数化（正确）：绕位姿自身原点旋转，平移修正直接作用于世界系
  p' = Rz(dyaw) @ (R0 @ s) + t0 + [dx,dy,0]
  => dx,dy 是纯粹的世界平移，无杠杆项。

检验：
  1) 打印每帧 |t0|，验证杠杆项量级
  2) 同一批 144 样本，两参数化的失败率 + 按帧聚类 CI
  3) 失败样本的 yaw/横向误差分布是否消失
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
    base = float(np.linalg.norm((Tb0 @ np.linalg.inv(Tk))[:3, 3]))
    if base > 0.12:
        continue
    h = vv[:2]/sp
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]), sp=float(sp), base=base))
    if len(frames) >= 12:
        break

print("\n### 0. 位姿到世界原点的距离 |t0|（杠杆项量级）")
tn = [float(np.linalg.norm(f["Tk"][:2, 3])) for f in frames]
for f, t in zip(frames, tn):
    print(f"  tk={f['tk']:6.0f}  |t0|={t:7.1f} m   8° 杠杆=2|t0|sin4°={2*t*np.sin(np.radians(4)):6.2f} m")
print(f"  |t0| med={np.median(tn):.1f} m  ->  8° 杠杆 med={2*np.median(tn)*np.sin(np.radians(4)):.2f} m "
      f"(相对 ±3m 网格占 {2*np.median(tn)*np.sin(np.radians(4))/3*100:.0f}%)")

NS = 12
SAMPLES = []
for fi in range(len(frames)):
    for k in range(NS):
        SAMPLES.append(dict(fi=fi, mag=float(rng.uniform(1.0, 2.5)),
                            dth=float(rng.uniform(-180, 180)), dyaw=float(rng.uniform(-8, 8))))

def make_T0(fr, smp):
    a = np.arctan2(fr["h3"][1], fr["h3"][0]) + np.radians(smp["dth"])
    T0 = fr["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + np.array([np.cos(a), np.sin(a), 0.0])*smp["mag"]
    Rz = np.eye(3); a2 = np.radians(smp["dyaw"])
    Rz[:2, :2] = [[np.cos(a2), -np.sin(a2)], [np.sin(a2), np.cos(a2)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    return T0

NSC = 200
def search_batched(tree, srcp, T0, rngm, step, yaw_rng, yaw_step, mode, sigma=0.5):
    """mode='origin' 旧参数化(绕世界原点) | 'self' 新参数化(绕位姿自身)

    srcp: 已在 T0 传感器系的点。
    """
    s = srcp[::max(1, len(srcp)//NSC)][:NSC]; M = len(s)
    R0, t0 = T0[:3, :3], T0[:3, 3]
    if mode == "origin":
        base = (R0 @ s.T).T + t0          # 世界系
        off = t0                          # 候选: Rz@base + [dx,dy,0]
    else:  # self
        base = (R0 @ s.T).T               # 只旋转到世界方向，不平移 => 绕自身
        off = t0                          # 候选: Rz@base + t0 + [dx,dy,0]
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
        P[:, 0] = x0*cx - y0*sx + off[0] + ddx
        P[:, 1] = x0*sx + y0*cx + off[1] + ddy
    P[:, 2] = z0 + off[2]
    d, _ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    return dxs[b], dys[b], cands[b][2]

def apply_cand(T0, dx, dy, dw, mode):
    if mode == "origin":
        return ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    T = T0.copy()
    T[:3, :3] = ML.rot_z(dw) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + np.array([dx, dy, 0.0])
    return T

def run(src, Tk, T0, mode):
    dx, dy, dw = search_batched(tree50, src, T0, 3.0, 1.0, 6.0, 3.0, mode)
    Tb = apply_cand(T0, dx, dy, dw, mode)
    dx, dy, dw = search_batched(tree50, src, Tb, 1.0, 0.25, 3.0, 1.5, mode)
    Ts = apply_cand(Tb, dx, dy, dw, mode)
    Tf, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    dT = Tf @ np.linalg.inv(Tk); dp = dT[:3, 3]
    h = frames_cur["h3"][:2]
    return dict(e=float(np.linalg.norm(dp)),
                e_h=float(np.hypot(dp[0], dp[1])), dz=float(dp[2]),
                along=float(dp[:2] @ h), lat=float(-dp[0]*h[1] + dp[1]*h[0]),
                yaw=float(np.degrees(np.arctan2(dT[1, 0], dT[0, 0]))),
                inl=float(inl), rms=float(rms))

print("\n跑 144 样本 × 2 参数化 ...", flush=True)
res = {"origin": [], "self": []}
for si, smp in enumerate(SAMPLES):
    fr = frames[smp["fi"]]; frames_cur = fr
    T0 = make_T0(fr, smp)
    for mode in ("origin", "self"):
        d = run(fr["src"], fr["Tk"], T0, mode)
        d.update(fi=smp["fi"], mag=smp["mag"], ok=bool(d["e"] - fr["base"] <= 0.10))
        res[mode].append(d)
    if (si+1) % 36 == 0:
        print(f"  {si+1}/{len(SAMPLES)}", flush=True)

def cluster_boot(rows, B=2000):
    by = {}
    for r_ in rows:
        by.setdefault(r_["fi"], []).append(not r_["ok"])
    keys = list(by.keys())
    bs = []
    for _ in range(B):
        kk = rng.choice(keys, size=len(keys), replace=True)
        vals = []
        for k in kk: vals.extend(by[k])
        bs.append(np.mean(vals))
    return np.mean([np.mean(by[k]) for k in keys]), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

print("\n" + "="*92)
print("### 1. 两参数化对比（n=144，按帧聚类 95% CI）")
print("="*92)
for mode in ("origin", "self"):
    p, lo, hi = cluster_boot(res[mode])
    em = np.median([x["e"] for x in res[mode]])
    yaw = np.median([abs(x["yaw"]) for x in res[mode]])
    print(f"  {mode:7s} 失败={p*100:5.1f}%  CI=[{lo*100:4.1f}%,{hi*100:4.1f}%]  e_med={em:6.3f}m  |yaw|_med={yaw:5.2f}°")

o_ok = np.array([x["ok"] for x in res["origin"]]); s_ok = np.array([x["ok"] for x in res["self"]])
print(f"\n  配对: 只有origin对={(o_ok&~s_ok).sum()}  只有self对={(~o_ok&s_ok).sum()}  "
      f"都对={(o_ok&s_ok).sum()}  都错={(~o_ok&~s_ok).sum()}")

print("\n### 2. self 参数化下残余失败样本")
fails = [x for x in res["self"] if not x["ok"]]
print(f"  失败 {len(fails)}/144")
for x in fails[:15]:
    print(f"    mag={x['mag']:.2f} e={x['e']:6.2f} e_h={x['e_h']:5.2f} dz={x['dz']:+5.2f} "
          f"along={x['along']:+6.2f} lat={x['lat']:+6.2f} yaw={x['yaw']:+5.2f} inl={x['inl']:.2f} rms={x['rms']:.3f}")
if fails:
    print(f"  残余失败 |yaw| med={np.median([abs(x['yaw']) for x in fails]):.2f}°  "
          f"|dz| med={np.median([abs(x['dz']) for x in fails]):.2f}")

json.dump(dict(frames=[dict(tk=f["tk"], sp=f["sp"], base=f["base"],
                            t0n=float(np.linalg.norm(f["Tk"][:2, 3]))) for f in frames],
               res=res), open("experiments/a5/a5_param.json", "w"), indent=1)
print("\n-> experiments/a5/a5_param.json")
