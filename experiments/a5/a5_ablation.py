#!/usr/bin/env python3
"""A5 消融（修正版，2026-12-08 夜）。

旧版 a5_ablation.py 的 search() 自带两个已定位缺陷：
  (1) 绕世界原点旋转 p'=Rz·(R0·s+t0)+d，|t0| 数十米时 yaw 有杠杆项（§15.4）；
  (2) sigma 固定 0.5，不与步长耦合，真解落格点间被判零分（§16）。
所以旧 a5_ablation.json（full 12.5%）是被污染的，不能进论文。

本版【不复制逻辑】：直接调用线上已修正的 map_localizer.correlative_align，
保证消融与线上/ A3 同一口径（绕自身旋转 + sigma_eff=max(sigma,1.5·step)）。

消融维度（同一批固定样本）：
  MODE   : pure(纯ICP) / fine_only(±1/0.25/±3°) / coarse_only(±3/1.0/±6°) / full
  STEP   : 粗搜步长 0.5/1.0/1.5/2.0（range=3.0 固定）
  RANGE  : 粗搜范围 1.0/2.0/3.0/4.0（step=1.0 固定）
  YAWR   : 粗搜 yaw 0/3/6/12°（step 3° 固定）
  VOX    : 搜索用图体素 0.25/0.50/1.00
  NSC    : 搜索打分点数 50/100/200/400（通过预子采样 src 实现）

样本：20 帧（base<0.12）× 每帧 5 个注入偏移（沿航向 ±40° 扇区，1.0–3.0 m，
yaw ±8°），固定随机种子。判据 fail := e - base > 0.10 m。
每个失败率配【按帧聚类 bootstrap 95% CI】（小样本 CI 必须报）。

输出 a5_ablation.json。
"""
import numpy as np
import os
import sys
import time
import rosbag
import json

sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:                                    # 进度上报是可选装饰
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass
        def fail(self, *a, **k): pass


SEED = 20261208
rng = np.random.default_rng(SEED)
NFRAME = 20
NOFF = 5

MAP_DIR = "map/loc_robust_1123_222906"
BAG = "loc_robust.bag"

raw = ML.read_pcd_xyz(os.path.join(MAP_DIR, "all_downsampled_points.pcd"))
print("构建地图树（搜索用多体素 + 精配用 0.25）...", flush=True)
TREES = {}
for v in (0.25, 0.50, 1.00):
    p = ML.voxel_downsample(raw, v)
    TREES[v] = (p, cKDTree(p))
    print(f"  vox{v:.2f}: {len(p)} pts", flush=True)
mp25, tree25 = TREES[0.25]
mn25, _ = ML.estimate_features(mp25, k=10)

# 位姿样条
r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts_, tvec, qq = r[:, 0], r[:, 1:4], r[:, 4:8]
tr = ts_ - ts_[0]
cs_t = [CubicSpline(tr, tvec[:, i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:, i]) for i in range(3)]


def pose_at(tk):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
    T[:3, 3] = [c(tk) for c in cs_t]
    return T


def vel_at(tk, e=0.01):
    tk = np.clip(tk, e, tr[-1] - e)
    return (np.array([c(tk + e) for c in cs_t])
            - np.array([c(tk - e) for c in cs_t])) / (2 * e)


# 取候选帧（全轨迹均匀取样）
bg = rosbag.Bag(BAG)
allframes = []
i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i % 20 == 0 and i >= 20:
        n, ps = m.width * m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields],
                       "formats": ["<f4"] * len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        rb = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([rb["x"], rb["y"], rb["z"]], 1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        allframes.append((m.header.stamp.to_sec() - ts_[0], xyz))
    i += 1
bg.close()
print(f"候选帧 {len(allframes)}", flush=True)

# 选 base<0.12 且速度>1 m/s 的帧
frames = []
for tk, xyz in allframes:
    Tk = pose_at(tk)
    src = ML.voxel_downsample((Tk[:3, :3].T @ (xyz - Tk[:3, 3]).T).T, 0.10)
    vv = vel_at(tk)
    sp = float(np.linalg.norm(vv[:2]))
    if len(src) < 150 or sp < 1.0:
        continue
    Tb0, _, _ = ML.point_to_plane(src, mp25, mn25, tree25, Tk.copy(),
                                  max_dist=0.4, iters=30)
    base = float(np.linalg.norm((Tb0 @ np.linalg.inv(Tk))[:3, 3]))
    if base > 0.12:
        continue
    h = vv[:2] / sp
    frames.append(dict(tk=tk, src=src, Tk=Tk, h3=np.array([h[0], h[1], 0.0]),
                       sp=sp, base=base))
    if len(frames) >= NFRAME:
        break
print(f"选定 {len(frames)} 帧", flush=True)

# 固定注入偏移样本
SAMPLES = []
for fi in range(len(frames)):
    for k in range(NOFF):
        mag = rng.uniform(1.0, 3.0)
        dth = np.radians(rng.uniform(-40, 40))
        dyaw = rng.uniform(-8, 8)
        SAMPLES.append(dict(fi=fi, mag=float(mag), dth=float(np.degrees(dth)),
                            dyaw=float(dyaw)))
print(f"样本 {len(SAMPLES)} 个（{len(frames)} 帧 × {NOFF}）", flush=True)


def make_T0(fr, smp):
    a = np.arctan2(fr["h3"][1], fr["h3"][0]) + np.radians(smp["dth"])
    d = np.array([np.cos(a), np.sin(a), 0.0]) * smp["mag"]
    T0 = fr["Tk"].copy()
    T0[:3, 3] = T0[:3, 3] + d
    Rz = np.eye(3)
    a2 = np.radians(smp["dyaw"])
    Rz[:2, :2] = [[np.cos(a2), -np.sin(a2)], [np.sin(a2), np.cos(a2)]]
    T0[:3, :3] = Rz @ T0[:3, :3]
    return T0


def sub(src, n):
    """把 src 预子采样到 ~n 点（模拟不同打分点数；线上内部再截 400）。"""
    if n is None or n >= len(src):
        return src
    return src[::max(1, len(src) // n)][:n]


def run(smp, mode="full", rngm=3.0, step=1.0, yaw_rng=6.0, yaw_step=3.0,
        vox=0.50, nsc=None):
    """执行一次配准，返回 (err, t_search, t_fine)。

    搜索【复用线上 correlative_align】（绕自身 + sigma 耦合），不复制逻辑。
    """
    fr = frames[smp["fi"]]
    src = fr["src"]
    Tk = fr["Tk"]
    T0 = make_T0(fr, smp)
    tree = TREES[vox][1]
    ssrc = sub(src, nsc)

    t0 = time.perf_counter()
    if mode == "pure":
        Ts = T0
    elif mode == "fine_only":
        Ts, _, _, _ = ML.correlative_align(ssrc, TREES[vox][0], tree, T0,
                                           range_m=1.0, step_m=0.25,
                                           yaw_range_deg=3.0, yaw_step_deg=1.5)
    elif mode == "coarse_only":
        Ts, _, _, _ = ML.correlative_align(ssrc, TREES[vox][0], tree, T0,
                                           range_m=rngm, step_m=step,
                                           yaw_range_deg=yaw_rng, yaw_step_deg=yaw_step)
    else:  # full：粗搜 + 细搜
        Tb, _, _, _ = ML.correlative_align(ssrc, TREES[vox][0], tree, T0,
                                           range_m=rngm, step_m=step,
                                           yaw_range_deg=yaw_rng, yaw_step_deg=yaw_step)
        Ts, _, _, _ = ML.correlative_align(ssrc, TREES[vox][0], tree, Tb,
                                           range_m=1.0, step_m=0.25,
                                           yaw_range_deg=3.0, yaw_step_deg=1.5)
    t_search = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    Tf, inl, rms = ML.point_to_plane(src, mp25, mn25, tree25, Ts,
                                     max_dist=0.4, iters=30)
    t_fine = (time.perf_counter() - t0) * 1000
    e = float(np.linalg.norm((Tf @ np.linalg.inv(Tk))[:3, 3]))
    return e, t_search, t_fine


BASE = {k: f["base"] for k, f in enumerate(frames)}


def boot_ci(fail_flags, fi_index, nboot=2000, seed0=SEED):
    """按帧聚类 bootstrap 95% CI（重采样帧，不是样本）。"""
    rs = np.random.default_rng(seed0)
    f = np.array(fail_flags, dtype=float)
    fi = np.array(fi_index)
    uf = np.unique(fi)
    idx_by_frame = {u: np.where(fi == u)[0] for u in uf}
    rates = []
    for _ in range(nboot):
        pick = rs.choice(uf, size=len(uf), replace=True)
        vals = np.concatenate([idx_by_frame[u] for u in pick])
        rates.append(f[vals].mean())
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def evaluate(name, **over):
    rows = []
    for smp in SAMPLES:
        e, ts_, tf_ = run(smp, **over)
        ok = (e - BASE[smp["fi"]]) <= 0.10
        rows.append(dict(fi=smp["fi"], mag=smp["mag"], dth=smp["dth"],
                         dyaw=smp["dyaw"], e=e, base=BASE[smp["fi"]],
                         ok=bool(ok), t_s=ts_, t_f=tf_))
    fl = [not r["ok"] for r in rows]
    fail = float(np.mean(fl))
    lo, hi = boot_ci(fl, [r["fi"] for r in rows])
    ts_m = float(np.median([r["t_s"] for r in rows]))
    tf_m = float(np.median([r["t_f"] for r in rows]))
    em = float(np.median([r["e"] for r in rows]))
    print(f"  {name:30s} fail={fail*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}]  "
          f"err_med={em:5.2f}m  t_search={ts_m:6.1f}ms t_fine={tf_m:5.1f}ms", flush=True)
    return dict(name=name, fail=fail, fail_ci=[lo, hi], err_med=em,
                t_search=ts_m, t_fine=tf_m, t_total=ts_m + tf_m, rows=rows)


REP = Reporter("A5 消融重跑（复用线上 correlative_align）", total=24)
R = {}

print("\n" + "=" * 100)
print(f"### 1. 部件消融（同一批 {len(SAMPLES)} 样本）")
print("=" * 100)
R["pure"] = evaluate("纯ICP（无搜索）", mode="pure")
R["fine_only"] = evaluate("仅细搜(±1/0.25/±3°)", mode="fine_only")
R["coarse_only"] = evaluate("仅粗搜(±3/1.0/±6°)+精配", mode="coarse_only")
R["full"] = evaluate("完整(粗+细+精配)", mode="full")
REP.update(4, note="部件消融完成")

print("\n" + "=" * 100)
print("### 2. 粗搜步长敏感度（range=3.0 固定）")
print("=" * 100)
for s in (0.5, 1.0, 1.5, 2.0):
    R[f"step{s}"] = evaluate(f"step={s}", step=s)
REP.update(8, note="步长敏感度完成")

print("\n" + "=" * 100)
print("### 3. 粗搜范围敏感度（step=1.0 固定）")
print("=" * 100)
for rg in (1.0, 2.0, 3.0, 4.0):
    R[f"rng{rg}"] = evaluate(f"range=±{rg} m", rngm=rg)
REP.update(12, note="范围敏感度完成")

print("\n" + "=" * 100)
print("### 4. 粗搜 yaw 覆盖（step 3° 固定）")
print("=" * 100)
for y in (0.0, 3.0, 6.0, 12.0):
    R[f"yaw{y}"] = evaluate(f"yaw=±{y:.0f}°", yaw_rng=y, yaw_step=3.0)
REP.update(16, note="yaw 覆盖完成")

print("\n" + "=" * 100)
print("### 5. 搜索用图体素密度")
print("=" * 100)
for v in (0.25, 0.50, 1.00):
    R[f"vox{v}"] = evaluate(f"search vox={v}", vox=v)
REP.update(19, note="体素完成")

print("\n" + "=" * 100)
print("### 6. 打分点数")
print("=" * 100)
for n in (50, 100, 200, 400):
    R[f"nsc{n}"] = evaluate(f"nscore={n}", nsc=n)
REP.update(23, note="打分点数完成")

# ===== 7. 残余失败模式 =====
print("\n" + "=" * 100)
print("### 7. 残余失败模式（完整方法，误差沿航向/横向/yaw 分解）")
print("=" * 100)
decomp = []
for smp in SAMPLES:
    fr = frames[smp["fi"]]
    e, _, _ = run(smp, mode="full")
    Tf = None
    # 重跑取最终变换做分解
    Tk = fr["Tk"]
    T0 = make_T0(fr, smp)
    Tb, _, _, _ = ML.correlative_align(fr["src"], TREES[0.50][0], TREES[0.50][1], T0,
                                       range_m=3.0, step_m=1.0,
                                       yaw_range_deg=6.0, yaw_step_deg=3.0)
    Ts, _, _, _ = ML.correlative_align(fr["src"], TREES[0.50][0], TREES[0.50][1], Tb,
                                       range_m=1.0, step_m=0.25,
                                       yaw_range_deg=3.0, yaw_step_deg=1.5)
    Tf, _, _ = ML.point_to_plane(fr["src"], mp25, mn25, tree25, Ts,
                                 max_dist=0.4, iters=30)
    dT = Tf @ np.linalg.inv(Tk)
    dp = dT[:3, 3]
    h = fr["h3"][:2]
    along = float(dp[:2] @ h)
    lat = float(dp[0] * (-h[1]) + dp[1] * h[0])
    dyaw_e = float(np.degrees(np.arctan2(dT[1, 0], dT[0, 0])))
    decomp.append(dict(ok=bool((e - BASE[smp["fi"]]) <= 0.10), e=e,
                       along=along, lat=lat, yaw=dyaw_e,
                       mag=smp["mag"], dth=smp["dth"], dyaw=smp["dyaw"]))
fb = [d for d in decomp if not d["ok"]]
ok_d = [d for d in decomp if d["ok"]]
print(f"成功 n={len(ok_d)} / 失败 n={len(fb)}")
if fb:
    print(f"  失败：|along|/|err| med="
          f"{np.median([abs(d['along'])/max(abs(d['e']),1e-6) for d in fb]):.2f}  "
          f"|lat|/|err| med="
          f"{np.median([abs(d['lat'])/max(abs(d['e']),1e-6) for d in fb]):.2f}  "
          f"yaw med={np.median([abs(d['yaw']) for d in fb]):.1f}°  "
          f"e med={np.median([d['e'] for d in fb]):.2f}m")

# 失败率 vs 注入幅度
print("\n### 失败率 vs 注入幅度（完整方法）")
for lo, hi in [(1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]:
    sub_ = [r for r in R["full"]["rows"] if lo <= r["mag"] < hi]
    if sub_:
        print(f"  mag∈[{lo},{hi}): n={len(sub_):2d}  "
              f"失败率={np.mean([not r['ok'] for r in sub_])*100:.0f}%")

json.dump(dict(seed=SEED, nframe=len(frames), noff=NOFF, nsample=len(SAMPLES),
               frames=[dict(tk=f["tk"], sp=f["sp"], base=f["base"],
                            n=int(len(f["src"]))) for f in frames],
               ablation={k: dict(name=v["name"], fail=v["fail"],
                                 fail_ci=v["fail_ci"], err_med=v["err_med"],
                                 t_search=v["t_search"], t_fine=v["t_fine"],
                                 t_total=v["t_total"]) for k, v in R.items()},
               rows_by_config={k: v["rows"] for k, v in R.items()},
               decomp=decomp),
          open("experiments/a5/a5_ablation.json", "w"), indent=1)
print("\n-> experiments/a5/a5_ablation.json")
REP.done(f"{len(frames)} 帧 × {NOFF} 偏移，{len(R)} 配置完成")
