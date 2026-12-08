#!/usr/bin/env python3
"""A3：BCR 的算力账 —— 实测一帧做 K 次 ICP 的耗时。

关键设计（决定成败）：
  * KD-tree 只建一次，K 次 ICP 共享（对应点搜索是 ICP 的主要成本）
  * 种子只沿【航向】1D 铺开（延迟位移是 1D 量），不是 2D 网格
  * 逐次 ICP 记录耗时，得到 单次ICP ms 与 K 次总 ms

输出：不同 K 下的总耗时、每帧预算是否够（实时 = 100ms 周期内 10-30ms）。
用法: a3_timing.py MAP CACHE BAG K_LIST
"""
import numpy as np, os, sys, time, rosbag, json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR = sys.argv[1]; CACHE = sys.argv[2]; BAG = sys.argv[3]
KLIST = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1,4,8,16,27,49]

z = np.load(CACHE); mpts, mnrm = z["pts"], z["nrm"]
print(f"map pts={len(mpts)}", flush=True)

# --- 建 KD-tree（只建一次）---
t0 = time.perf_counter()
tree = cKDTree(mpts)
t_tree = (time.perf_counter()-t0)*1000
print(f"KD-tree build: {t_tree:.0f} ms (只建一次, 可离线)", flush=True)

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp(src, T0, max_dist=0.6, iters=30, tree=tree, mpts=mpts, mnrm=mnrm):
    R, t = T0[:3,:3].copy(), T0[:3,3].copy()
    for _ in range(iters):
        p = (R@src.T).T + t
        d, idx = tree.query(p)          # <-- 主要成本
        mask = d < max_dist
        if mask.sum() < 30: break
        q, n, pp = mpts[idx[mask]], mnrm[idx[mask]], p[mask]
        J = np.zeros((len(pp),6)); J[:,:3] = np.cross(pp,n); J[:,3:] = n
        b = np.einsum("ij,ij->i", n, (q-pp))
        xa, *_ = np.linalg.lstsq(J, b, rcond=1e-6)
        R = rodrigues(xa[:3]) @ R; t = t + xa[3:]
    return np.vstack([np.hstack([R, t.reshape(3,1)]), [0,0,0,1]])

# --- 取一帧 ---
r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts, tvec, qq = r[:,0], r[:,1:4], r[:,4:8]
tr = ts - ts[0]
cs_t = [CubicSpline(tr, tvec[:,i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:,i]) for i in range(3)]

bg = rosbag.Bag(BAG); picked = None; idx = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if idx == 300: 
        n, ps = m.width*m.height, m.point_step
        dt = np.dtype({"names":[f.name for f in m.fields],
                       "formats":["<f4"]*len(m.fields),
                       "offsets":[f.offset for f in m.fields], "itemsize":ps})
        raw = np.frombuffer(m.data, dtype=dt, count=n)
        xyz = np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        picked = (m.header.stamp.to_sec()-ts[0], xyz); break
    idx += 1
bg.close()
tk, xyz_w = picked
print(f"frame tk={tk:.1f} pts={len(xyz_w)}", flush=True)

Tk = np.eye(4)
Tk[:3,:3] = Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix()
Tk[:3,3] = [c(tk) for c in cs_t]
src = (Tk[:3,:3].T @ (xyz_w - Tk[:3,3]).T).T
if len(src) > 2200: src = src[::max(1,len(src)//2200)]
print(f"src pts (降采样后)={len(src)}", flush=True)

# 沿航向
v = (np.array([c(tk+0.01) for c in cs_t]) - np.array([c(tk-0.01) for c in cs_t]))/0.02
hd = v[:2]/np.linalg.norm(v[:2]); hd3 = np.array([hd[0],hd[1],0.0])
print(f"speed={np.linalg.norm(v[:2]):.2f} m/s", flush=True)

# --- 预热 ---
_ = icp(src, Tk)

# --- 单次 ICP 计时（重复 10 次）---
singles = []
for _ in range(10):
    t0 = time.perf_counter()
    _ = icp(src, Tk)
    singles.append((time.perf_counter()-t0)*1000)
print(f"\n单次 ICP (30 iters, max_dist=0.6): "
      f"med={np.median(singles):.2f} ms  min={min(singles):.2f}  max={max(singles):.2f}", flush=True)

# --- K 次种子（沿航向 1D，间距由 rho 决定）---
print(f"\n{'K':>4s} {'间距m':>7s} {'总ms':>9s} {'每ICPms':>9s} {'10Hz预算占用%':>12s}")
results = []
for K in KLIST:
    # 让 K 个种子覆盖 [0, (K-1)*spacing]，spacing 取 0.2m（对应 rho~0.4 保守）
    spacing = 0.2
    t0 = time.perf_counter()
    for k in range(K):
        T0 = Tk.copy()
        # 种子沿航向正负交替（覆盖延迟带来的前后位移）
        off = ((k+1)//2) * spacing * (1 if k % 2 == 0 else -1)
        T0[:3,3] = T0[:3,3] + hd3*off
        _ = icp(src, T0)
    tot = (time.perf_counter()-t0)*1000
    print(f"{K:4d} {spacing:7.2f} {tot:9.1f} {tot/K:9.2f} {tot/100*100:12.1f}")
    results.append(dict(K=K, total_ms=tot, per_icp_ms=tot/K, budget_pct=tot/100*100))

json.dump(dict(single_med_ms=float(np.median(singles)),
               single_min_ms=float(min(singles)), single_max_ms=float(max(singles)),
               tree_build_ms=t_tree, nsrc=len(src), results=results),
          open("experiments/a3/a3_timing.json","w"), indent=1)
print("\n-> experiments/a3/a3_timing.json")

# --- 树查询单独计时（ICP 的瓶颈）---
t0 = time.perf_counter()
for _ in range(100): tree.query(src)
print(f"\n仅 KD-tree query x100: {(time.perf_counter()-t0)*1000:.0f} ms -> 单次 {((time.perf_counter()-t0)*10):.2f} ms")
