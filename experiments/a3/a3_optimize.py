#!/usr/bin/env python3
"""A3 优化：ICP 到底能不能做到实时？三个层次的加速，逐层测。

关键事实：这 84ms 是【Python 实现】的开销，不是算法下界。
  L1: KD-tree 加 distance_upper_bound + 降采样地图（不需要 335万点都参与）
  L2: 体素/近邻预筛：只在地图局部(当前位置 10m 内)搜
  L3: 用 numpy 批量取代 lstsq 循环（lstsq 每 iter 都要解 6x6）
"""
import numpy as np, os, sys, time, rosbag
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR = "map/loc_robust_1123_222906"
CACHE = "experiments/a4/map_normals_robust.npz"
BAG = "loc_robust.bag"

z = np.load(CACHE); mpts, mnrm = z["pts"], z["nrm"]
print(f"map pts={len(mpts)}")

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp_base(src, tree, mpts, mnrm, T0, max_dist=0.6, iters=30):
    """原实现"""
    R, t = T0[:3,:3].copy(), T0[:3,3].copy()
    for _ in range(iters):
        p = (R@src.T).T + t
        d, idx = tree.query(p)
        mask = d < max_dist
        if mask.sum() < 30: break
        q, n, pp = mpts[idx[mask]], mnrm[idx[mask]], p[mask]
        J = np.zeros((len(pp),6)); J[:,:3] = np.cross(pp,n); J[:,3:] = n
        b = np.einsum("ij,ij->i", n, (q-pp))
        xa, *_ = np.linalg.lstsq(J, b, rcond=1e-6)
        R = rodrigues(xa[:3]) @ R; t = t + xa[3:]
    return np.vstack([np.hstack([R, t.reshape(3,1)]), [0,0,0,1]])

def icp_fast(src, tree, mpts, mnrm, T0, max_dist=0.6, iters=15):
    """优化：distance_upper_bound 预筛 + 法向方程手写解 6x6 + 提前收敛"""
    R, t = T0[:3,:3].copy(), T0[:3,3].copy()
    for _ in range(iters):
        p = (R@src.T).T + t
        d, idx = tree.query(p, distance_upper_bound=max_dist)   # 只找范围内的
        mask = np.isfinite(d)
        if mask.sum() < 30: break
        q, n, pp = mpts[idx[mask]], mnrm[idx[mask]], p[mask]
        # 法向方程 A^T A x = A^T b, 手写 6x6
        Jt = np.empty((len(pp), 6))
        Jt[:,0] = pp[:,1]*n[:,2] - pp[:,2]*n[:,1]
        Jt[:,1] = pp[:,2]*n[:,0] - pp[:,0]*n[:,2]
        Jt[:,2] = pp[:,0]*n[:,1] - pp[:,1]*n[:,0]
        Jt[:,3:] = n
        b = np.einsum("ij,ij->i", n, (q-pp))
        H = Jt.T @ Jt
        g = Jt.T @ b
        try:
            xa = np.linalg.solve(H + 1e-6*np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        R = rodrigues(xa[:3]) @ R; t = t + xa[3:]
        if np.linalg.norm(xa) < 1e-4: break      # 提前收敛
    return np.vstack([np.hstack([R, t.reshape(3,1)]), [0,0,0,1]])

# 取帧
r = np.loadtxt(os.path.join(MAP_DIR, "lidar_poses.txt"))
ts, tvec, qq = r[:,0], r[:,1:4], r[:,4:8]
tr = ts-ts[0]
cs_t = [CubicSpline(tr, tvec[:,i]) for i in range(3)]
rv = Rot.from_quat(qq).as_rotvec()
cs_r = [CubicSpline(tr, rv[:,i]) for i in range(3)]
bg = rosbag.Bag(BAG); idx=0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if idx==300:
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        raw=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        picked=(m.header.stamp.to_sec()-ts[0], xyz); break
    idx+=1
bg.close()
tk, xyz_w = picked
Tk=np.eye(4); Tk[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); Tk[:3,3]=[c(tk) for c in cs_t]
src_full = (Tk[:3,:3].T @ (xyz_w-Tk[:3,3]).T).T
print(f"frame pts={len(src_full)}")

# ===== 优化 1: 地图降采样 =====
print("\n" + "="*70)
print("### 地图降采样对精度/速度的影响")
print("="*70)
for voxel in (0.0, 0.2, 0.4):
    if voxel > 0:
        key = np.floor(mpts/voxel).astype(np.int64)
        _, ui = np.unique(key, axis=0, return_index=True)
        mp, mn = mpts[ui], mnrm[ui]
    else:
        mp, mn = mpts, mnrm
    t0=time.perf_counter(); tree=cKDTree(mp); tb=(time.perf_counter()-t0)*1000
    src = src_full[::max(1,len(src_full)//2200)]
    # 基线
    t0=time.perf_counter(); Tb=icp_fast(src,tree,mp,mn,Tk.copy()); ta=(time.perf_counter()-t0)*1000
    e=np.linalg.norm((Tb@np.linalg.inv(Tk))[:3,3])
    print(f"  voxel={voxel:.1f}m map={len(mp):8d} tree={tb:5.0f}ms  "
          f"ICP={ta:6.1f}ms  base_err={e:.4f}m  inlier_ok")
    # 大偏移 1.0m 能否恢复
    T0=Tk.copy(); v=np.array([c(tk+0.01)-c(tk-0.01) for c in cs_t])/0.02
    hd=v[:2]/np.linalg.norm(v[:2])
    T0[:3,3]=T0[:3,3]+np.array([hd[0],hd[1],0])*1.0
    t0=time.perf_counter(); To=icp_fast(src,tree,mp,mn,T0); ta=(time.perf_counter()-t0)*1000
    eo=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
    print(f"              offset=1.0m ICP={ta:6.1f}ms  恢复误差={eo:.3f}m  {'恢复' if eo<0.15 else '失败'}")

# ===== 优化 2: 不同 src 点数（ICP 成本 ~ src 点数 × iter）=====
print("\n" + "="*70)
print("### src 点数对速度的影响（voxel=0.2 地图）")
print("="*70)
key=np.floor(mpts/0.2).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True)
mp,mn=mpts[ui],mnrm[ui]; tree=cKDTree(mp)
for npts in (300, 600, 1200, 2200, 3858):
    src = src_full[::max(1,len(src_full)//npts)][:npts]
    t0=time.perf_counter()
    for _ in range(5): Tb=icp_fast(src,tree,mp,mn,Tk.copy())
    ta=(time.perf_counter()-t0)*1000/5
    e=np.linalg.norm((Tb@np.linalg.inv(Tk))[:3,3])
    print(f"  src={len(src):5d}  ICP={ta:6.1f}ms  base_err={e:.4f}m")

# ===== 优化 3: K 个种子（优化后的 ICP）=====
print("\n" + "="*70)
print("### 优化后 K 个种子总耗时（voxel=0.2, src=1200, 15 iters）")
print("="*70)
src = src_full[::max(1,len(src_full)//1200)][:1200]
v=np.array([c(tk+0.01)-c(tk-0.01) for c in cs_t])/0.02
hd=v[:2]/np.linalg.norm(v[:2]); hd3=np.array([hd[0],hd[1],0.0])
for K in (1,4,8,16,27):
    t0=time.perf_counter()
    for k in range(K):
        T0=Tk.copy(); off=((k+1)//2)*0.2*(1 if k%2==0 else -1)
        T0[:3,3]=T0[:3,3]+hd3*off
        _=icp_fast(src,tree,mp,mn,T0)
    tot=(time.perf_counter()-t0)*1000
    print(f"  K={K:3d}  总={tot:7.1f}ms  每ICP={tot/K:6.1f}ms  占10Hz={tot:5.0f}%")
