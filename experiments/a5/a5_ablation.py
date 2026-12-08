#!/usr/bin/env python3
"""A5 消融：方法三部件各自贡献 + 关键参数敏感度 + 残余失败模式。

方法 = 粗搜（±R m, step S, yaw ±Y°）→ 细搜（±1.0 m, step 0.25, yaw ±3°）
       → 单次点对面精配。

消融维度（同一批固定样本，保证可比）：
  MODE   : pure(纯ICP) / coarse_only / fine_only / full
  STEP   : 粗搜步长 0.5/1.0/1.5/2.0（R=3.0 固定）
  RANGE  : 粗搜范围 1.0/2.0/3.0/4.0（step 1.0 固定）
  YAWR   : 粗搜 yaw 范围 0/3/6/12°（step 3° 固定）
  VOX    : 搜索用图体素 0.25/0.50/1.00
  NSC    : 打分点数 50/100/200/400
  + 残余失败模式：误差在沿航向/横向/yaw 的分解

样本：12 帧（base<0.12）× 每帧 4 个注入偏移（沿航向 ±40° 扇区，幅度 1.0–2.5 m，
yaw ±8°），固定随机种子。判据 fail := e - base > 0.10 m。

输出 a5_ablation.json 供绘图/写作。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

SEED = 20261208
rng = np.random.default_rng(SEED)

MAP_DIR = "map/loc_robust_1123_222906"; BAG = "loc_robust.bag"
raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
print("构建地图树（搜索用多种体素 + 精配用 0.25）...", flush=True)
TREES = {}
for v in (0.25, 0.50, 1.00):
    p = ML.voxel_downsample(raw, v)
    TREES[v] = (p, cKDTree(p))
    print(f"  vox{v:.2f}: {len(p)} pts", flush=True)
mp25, tree25 = TREES[0.25]
mn25, _ = ML.estimate_features(mp25, k=10)

# 位姿样条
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

# 取候选帧（先粗扫，命中 base<0.12 的收 12 帧）
bg = rosbag.Bag(BAG); allframes = []; i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 11 == 0 and i >= 33:
        n, ps = m.width*m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields], "formats": ["<f4"]*len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        allframes.append((m.header.stamp.to_sec()-ts_[0], xyz))
    i += 1
bg.close()
print(f"候选帧 {len(allframes)}", flush=True)

def prep(tk, xyz):
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk); sp = np.linalg.norm(vv[:2])
    h = vv[:2]/sp if sp > 1e-6 else np.array([1.0, 0.0])
    return Tk, src, np.array([h[0], h[1], 0.0]), sp

frames = []
for tk, xyz in allframes:
    Tk, src, h3, sp = prep(tk, xyz)
    if len(src) < 150 or sp < 1.0:
        continue
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(), max_dist=0.4, iters=30)
    base = float(np.linalg.norm((Tb0 @ np.linalg.inv(Tk))[:3, 3]))
    if base > 0.12:
        continue
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=h3, sp=float(sp), base=base))
    if len(frames) >= 12:
        break
print(f"选定 {len(frames)} 帧", flush=True)

# 固定注入偏移样本
SAMPLES = []
for fi, fr in enumerate(frames):
    for k in range(4):
        mag = rng.uniform(1.0, 2.5)
        dth = np.radians(rng.uniform(-40, 40))
        dyaw = rng.uniform(-8, 8)
        SAMPLES.append(dict(fi=fi, mag=float(mag), dth=float(np.degrees(dth)),
                            dyaw=float(dyaw)))
print(f"样本 {len(SAMPLES)} 个（{len(frames)} 帧 × 4）", flush=True)

def make_T0(fr, smp):
    a = np.arctan2(fr["h3"][1], fr["h3"][0]) + np.radians(smp["dth"])
    d = np.array([np.cos(a), np.sin(a), 0.0]) * smp["mag"]
    T0 = fr["Tk"].copy(); T0[:3, 3] = T0[:3, 3] + d
    Rz = np.eye(3); a2 = np.radians(smp["dyaw"])
    Rz[:2, :2] = [[np.cos(a2), -np.sin(a2)], [np.sin(a2), np.cos(a2)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    return T0

def search(tree, src, T0, rngm, step, yaw_rng, yaw_step, nscore=200, sigma=0.5):
    s = src[::max(1, len(src)//nscore)][:nscore]; M = len(s)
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
    return dxs[b], dys[b], cands[b][2]

def run(cfg):
    """执行一次配准，返回 (err, t_search, t_fine)"""
    fr = frames[cfg["fi"]]; src = fr["src"]; Tk = fr["Tk"]
    T0 = make_T0(fr, cfg)
    tree = TREES[cfg["vox"]][1]
    mode = cfg["mode"]
    t0 = time.perf_counter()
    if mode == "pure":
        Ts = T0.copy()
    elif mode == "fine_only":
        dx, dy, dw = search(tree, src, T0, 1.0, 0.25, 3.0, 1.5, cfg["nsc"])
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    elif mode == "coarse_only":
        dx, dy, dw = search(tree, src, T0, cfg["rngm"], cfg["step"], cfg["yaw_rng"], 3.0, cfg["nsc"])
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
    else:  # full
        dx, dy, dw = search(tree, src, T0, cfg["rngm"], cfg["step"], cfg["yaw_rng"], cfg["yaw_step"], cfg["nsc"])
        Tb = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), T0)
        dx, dy, dw = search(tree, src, Tb, 1.0, 0.25, 3.0, 1.5, cfg["nsc"])
        Ts = ML.compose(ML.T_from_rt(ML.rot_z(dw), [dx, dy, 0.0]), Tb)
    t_search = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter()
    Tf, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts, max_dist=0.4, iters=30)
    t_fine = (time.perf_counter()-t0)*1000
    e = float(np.linalg.norm((Tf @ np.linalg.inv(Tk))[:3, 3]))
    return e, t_search, t_fine, Tf

BASE = {k: f["base"] for k, f in enumerate(frames)}
def evaluate(name, **over):
    rows = []
    for smp in SAMPLES:
        cfg = dict(fi=smp["fi"], mag=smp["mag"], dth=smp["dth"], dyaw=smp["dyaw"],
                   mode="full", rngm=3.0, step=1.0, yaw_rng=6.0, yaw_step=3.0,
                   vox=0.50, nsc=200)
        cfg.update(over)
        e, ts_, tf_, Tf = run(cfg)
        ok = (e - BASE[cfg["fi"]]) <= 0.10
        rows.append(dict(**{k: cfg[k] for k in ("fi", "mag", "dth", "dyaw", "mode",
                                               "rngm", "step", "yaw_rng", "vox", "nsc")},
                         e=e, base=BASE[cfg["fi"]], ok=bool(ok), t_s=ts_, t_f=tf_))
    fail = np.mean([not r["ok"] for r in rows])
    ts_m = np.median([r["t_s"] for r in rows]); tf_m = np.median([r["t_f"] for r in rows])
    em = np.median([r["e"] for r in rows])
    print(f"  {name:32s} fail={fail*100:5.0f}%  err_med={em:6.2f}m  "
          f"t_search={ts_m:7.1f}ms t_fine={tf_m:5.1f}ms  total={ts_m+tf_m:7.1f}ms", flush=True)
    return dict(name=name, fail=float(fail), err_med=float(em),
                t_search=float(ts_m), t_fine=float(tf_m),
                t_total=float(ts_m+tf_m), rows=rows)

print("\n" + "="*100)
print("### 1. 部件消融（同一批 48 样本）")
print("="*100)
R = {}
R["pure"]        = evaluate("纯ICP（无搜索）", mode="pure")
R["fine_only"]   = evaluate("仅细搜(±1m/0.25)", mode="fine_only")
R["coarse_only"] = evaluate("仅粗搜(±3m/1.0)+精配", mode="coarse_only")
R["full"]        = evaluate("完整(粗+细+精配)", mode="full")

print("\n" + "="*100)
print("### 2. 粗搜步长敏感度（±3.0 m 固定）")
print("="*100)
for s in (0.5, 1.0, 1.5, 2.0):
    R[f"step{s}"] = evaluate(f"step={s}", step=s)

print("\n" + "="*100)
print("### 3. 粗搜范围敏感度（step 1.0 固定）")
print("="*100)
for rg in (1.0, 2.0, 3.0, 4.0):
    R[f"rng{rg}"] = evaluate(f"range=±{rg} m", rngm=rg)

print("\n" + "="*100)
print("### 4. 粗搜 yaw 覆盖（step 3° 固定）")
print("="*100)
for y in (0.0, 3.0, 6.0, 12.0):
    R[f"yaw{y}"] = evaluate(f"yaw=±{y:.0f}°", yaw_rng=y, yaw_step=3.0)

print("\n" + "="*100)
print("### 5. 搜索用图体素密度")
print("="*100)
for v in (0.25, 0.50, 1.00):
    R[f"vox{v}"] = evaluate(f"search vox={v}", vox=v)

print("\n" + "="*100)
print("### 6. 打分点数")
print("="*100)
for n in (50, 100, 200, 400):
    R[f"nsc{n}"] = evaluate(f"nscore={n}", nsc=n)

# ===== 7. 残余失败模式 =====
print("\n" + "="*100)
print("### 7. 残余失败模式（完整方法，误差分解；仅看失败样本）")
print("="*100)
fails = [r for r in R["full"]["rows"] if not r["ok"]]
print(f"失败样本 {len(fails)}/{len(R['full']['rows'])}")
# 用真值帧重算误差向量分解
decomp = []
for r in R["full"]["rows"]:
    fr = frames[r["fi"]]; Tk = fr["Tk"]
    smp = dict(mag=r["mag"], dth=r["dth"], dyaw=r["dyaw"])
    cfg = dict(fi=r["fi"], **smp, mode="full", rngm=3.0, step=1.0, yaw_rng=6.0,
               yaw_step=3.0, vox=0.50, nsc=200)
    e, ts_, tf_, Tf = run(cfg)
    dT = Tf @ np.linalg.inv(Tk)
    dp = dT[:3, 3]
    h = fr["h3"][:2]
    along = float(dp[:2] @ h)
    lat = float(dp[0]*(-h[1]) + dp[1]*h[0])
    dyaw_e = float(np.degrees(np.arctan2(dT[1, 0], dT[0, 0])))
    decomp.append(dict(ok=r["ok"], e=e, along=along, lat=lat, yaw=dyaw_e,
                       mag=r["mag"], dth=r["dth"], dyaw=r["dyaw"]))
ok_d = [d for d in decomp if d["ok"]]
fb = [d for d in decomp if not d["ok"]]
print(f"\n成功 n={len(ok_d)}  |along|/|err| med={np.median([abs(d['along'])/max(abs(d['e']),1e-6) for d in ok_d]):.2f}")
if fb:
    ae = [abs(d["along"])/max(abs(d["e"]), 1e-6) for d in fb]
    print(f"失败 n={len(fb)}  |along|/|err| med={np.median(ae):.2f}  "
          f"|lat|/|err| med={np.median([abs(d['lat'])/max(abs(d['e']),1e-6) for d in fb]):.2f}")
    print(f"  失败样本 yaw 误差 med={np.median([abs(d['yaw']) for d in fb]):.1f}°  "
          f"位移误差 med={np.median([d['e'] for d in fb]):.2f}m")

# 按注入幅度分箱失败率（完整方法）
print("\n### 失败率 vs 注入幅度（完整方法）")
for lo, hi in [(1.0, 1.4), (1.4, 1.8), (1.8, 2.2), (2.2, 2.6)]:
    sub = [r for r in R["full"]["rows"] if lo <= r["mag"] < hi]
    if sub:
        print(f"  mag∈[{lo},{hi}): n={len(sub):2d}  失败率={np.mean([not r['ok'] for r in sub])*100:.0f}%")

json.dump(dict(seed=SEED, frames=[dict(tk=f["tk"], sp=f["sp"], base=f["base"],
                                       n=int(len(f["src"]))) for f in frames],
               ablation={k: dict(name=v["name"], fail=v["fail"], err_med=v["err_med"],
                                 t_search=v["t_search"], t_fine=v["t_fine"],
                                 t_total=v["t_total"]) for k, v in R.items()},
               decomp=decomp),
          open("experiments/a5/a5_ablation.json", "w"), indent=1)
print("\n-> experiments/a5/a5_ablation.json")
