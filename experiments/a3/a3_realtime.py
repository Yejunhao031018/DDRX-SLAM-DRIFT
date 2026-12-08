#!/usr/bin/env python3
"""A3 决定性测试：单次 ICP 能不能做到实时（<15ms）且不掉精度？

上一轮得到 84ms/次，且"降点数掉精度"。但有两个可疑点必须先证伪：
  1) scipy cKDTree.query 默认单线程。32 核机器上 workers=-1 可能 5-15x。
  2) 上一轮"降点数掉精度"是用 src[::k] 抽样，按雷达环序抽样会产生空间混叠，
     不是真实精度下界。正确做法是体素降采样。
  3) 之前 84ms 与"单次 query 55ms"自相矛盾（30 iter 不可能 84ms），
     必须插桩真实迭代次数。

本脚本测：
  A. query 单线程 vs workers=-1（全图 3.35M / 0.2m 体素图 / 局部子图）
  B. 权威 ICP + workers=-1 的真实耗时与迭代数
  C. 局部子图（25m 内）ICP 的耗时与精度、以及大偏移恢复率是否保持
"""
import numpy as np, os, sys, time, rosbag, json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR = "map/loc_robust_1123_222906"
CACHE = "experiments/a4/map_normals_robust.npz"
BAG = "loc_robust.bag"

z = np.load(CACHE); mpts, mnrm = z["pts"], z["nrm"]
print(f"map pts={len(mpts)}  scipy workers 支持测试中...", flush=True)

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp(src, tree, mp, mn, T0, max_dist=0.6, iters=30, workers=-1, tol=1e-4):
    R, t = T0[:3,:3].copy(), T0[:3,3].copy()
    nit = 0
    for _ in range(iters):
        nit += 1
        p = (R@src.T).T + t
        d, idx = tree.query(p, workers=workers)
        mask = d < max_dist
        if mask.sum() < 30: break
        q, n, pp = mp[idx[mask]], mn[idx[mask]], p[mask]
        J = np.zeros((len(pp),6)); J[:,:3] = np.cross(pp,n); J[:,3:] = n
        b = np.einsum("ij,ij->i", n, (q-pp))
        xa, *_ = np.linalg.lstsq(J, b, rcond=1e-6)
        R = rodrigues(xa[:3]) @ R; t = t + xa[3:]
        if np.linalg.norm(xa) < tol: break
    return np.vstack([np.hstack([R, t.reshape(3,1)]), [0,0,0,1]]), nit

# ---- 取 4 帧 ----
r = np.loadtxt(os.path.join(MAP_DIR,"lidar_poses.txt"))
ts,tvec,qq = r[:,0],r[:,1:4],r[:,4:8]; tr = ts-ts[0]
cs_t=[CubicSpline(tr,tvec[:,i]) for i in range(3)]
rv=Rot.from_quat(qq).as_rotvec(); cs_r=[CubicSpline(tr,rv[:,i]) for i in range(3)]
def pose_at(tk):
    T=np.eye(4); T[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); T[:3,3]=[c(tk) for c in cs_t]; return T
def vel_at(tk,e=0.01):
    tk=np.clip(tk,e,tr[-1]-e); return (np.array([c(tk+e) for c in cs_t])-np.array([c(tk-e) for c in cs_t]))/(2*e)

bg=rosbag.Bag(BAG); frames=[]; i=0
for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
    if i in (200,300,400,500):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        raw=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts[0],xyz))
    i+=1
bg.close()

# 准备一帧的 src（体素降采样，非 striding）
def voxel_down(P, v):
    if v<=0: return P
    key=np.floor(P/v).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True); return P[ui]

tk0, xyz0 = frames[1]
Tk0 = pose_at(tk0)
src0 = (Tk0[:3,:3].T @ (xyz0-Tk0[:3,3]).T).T
print(f"frame tk={tk0:.0f} raw={len(src0)}  voxel0.08 -> {len(voxel_down(src0,0.08))}", flush=True)

# ===== A. query 耗时：单线程 vs workers=-1 =====
print("\n"+"="*72); print("### A. KD-tree query 耗时（3858 点，单次查询）"); print("="*72)
full_tree = cKDTree(mpts)
# 0.2 体素图
key=np.floor(mpts/0.2).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True)
mp02, mn02 = mpts[ui], mnrm[ui]; tree02 = cKDTree(mp02)
# 局部子图 (25m 内)
dloc = np.linalg.norm(mpts - Tk0[:3,3], axis=1); loc = dloc < 25.0
mploc, mnloc = mpts[loc], mnrm[loc]; treeloc = cKDTree(mploc)
print(f"tree sizes: full={len(mpts)}  vox0.2={len(mp02)}  local25={len(mploc)}")
src = voxel_down(src0, 0.08)
for name, tr_ in [("full",full_tree),("vox0.2",tree02),("local25",treeloc)]:
    for wk in (1, -1):
        tr_.query(src, workers=wk)  # warm
        t0=time.perf_counter()
        for _ in range(20): tr_.query(src, workers=wk)
        ms=(time.perf_counter()-t0)/20*1000
        print(f"  {name:8s} workers={wk:2d}: {ms:6.2f} ms / query")

# ===== B. ICP 耗时（workers=-1），插桩迭代数 =====
print("\n"+"="*72); print("### B. 权威 ICP + workers=-1：耗时 / 迭代数 / 精度"); print("="*72)
srcs = voxel_down(src0, 0.08); print(f"src voxel0.08 = {len(srcs)} pts")
for name, tr_, mp_, mn_ in [("full",full_tree,mpts,mnrm),("vox0.2",tree02,mp02,mn02),("local25",treeloc,mploc,mnloc)]:
    _,nit = icp(srcs, tr_, mp_, mn_, Tk0.copy())  # warm
    ts_=[]
    for _ in range(5):
        t0=time.perf_counter(); Tb,nit=icp(srcs,tr_,mp_,mn_,Tk0.copy()); ts_.append((time.perf_counter()-t0)*1000)
    be=np.linalg.norm((Tb@np.linalg.inv(Tk0))[:3,3])
    print(f"  {name:8s}: ICP med={np.median(ts_):6.2f} ms  iters={nit}  base_err={be:.4f}")

# ===== C. 局部子图：大偏移恢复率是否保持 =====
print("\n"+"="*72); print("### C. local25 子图：不同偏移的恢复（应与全图一致）"); print("="*72)
v=vel_at(tk0); hd=v[:2]/np.linalg.norm(v[:2]); hd3=np.array([hd[0],hd[1],0.0])
print(f"{'frame':>6s} {'off':>5s} {'err':>7s} {'ok':>3s} {'ms':>7s} {'iters':>5s}  (local25, workers=-1)")
for tk, xyz in frames:
    Tk=pose_at(tk); src=voxel_down((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.08)
    if len(src)<200: continue
    vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
    dloc=np.linalg.norm(mpts-Tk[:3,3],axis=1); L=dloc<25.0
    trl=cKDTree(mpts[L]); mpl,mnl=mpts[L],mnrm[L]
    for off in (0.0,0.5,1.0,1.5):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        t0=time.perf_counter(); To,nit=icp(src,trl,mpl,mnl,T0); ms=(time.perf_counter()-t0)*1000
        e=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
        print(f"{tk:6.0f} {off:5.1f} {e:7.3f} {'Y' if e<0.15 else 'n':>3s} {ms:7.1f} {nit:5d}")
