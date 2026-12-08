#!/usr/bin/env python3
"""A3 修正：用【原始权威实现】重测。

上一版 a3_optimize.py 的 icp_fast 有 bug：
  - distance_upper_bound=max_dist 在小偏移时能恢复，但大偏移(1.0m)恢复不了，
    因为它把"先找最近点再判断是否在门限内"改成了"根本找不到就丢"，
    在大偏移时对应点太少，ICP 早停 -> 盆地被人工缩小。
本脚本用与 exp24 完全一致的 icp()，只测：
  1) 单次 ICP 真实耗时（2200 点 / 3858 点）
  2) 大偏移 0.5/1.0/1.5m 的真实恢复率
  3) 用 uncertainty-weighted 单次配准的可行性：把初始位姿的协方差
     沿航向放大 sigma = v*dt/3，看单次 ICP + 门限放宽能否吃下
"""
import numpy as np, os, time, rosbag, json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR = "map/loc_robust_1123_222906"; CACHE="experiments/a4/map_normals_robust.npz"; BAG="loc_robust.bag"
z=np.load(CACHE); mpts,mnrm=z["pts"],z["nrm"]

def rodrigues(w):
    th=np.linalg.norm(w)
    if th<1e-12: return np.eye(3)
    k=w/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp(src, tree, T0, max_dist=0.6, iters=30):
    """与 exp24 完全一致（权威实现）"""
    R,t=T0[:3,:3].copy(),T0[:3,3].copy()
    for _ in range(iters):
        p=(R@src.T).T+t
        d,idx=tree.query(p)           # 无 distance_upper_bound
        mask=d<max_dist
        if mask.sum()<30: break
        q,n,pp=mpts[idx[mask]],mnrm[idx[mask]],p[mask]
        J=np.zeros((len(pp),6)); J[:,:3]=np.cross(pp,n); J[:,3:]=n
        b=np.einsum("ij,ij->i",n,(q-pp))
        xa,*_=np.linalg.lstsq(J,b,rcond=1e-6)
        R=rodrigues(xa[:3])@R; t=t+xa[3:]
    return np.vstack([np.hstack([R,t.reshape(3,1)]),[0,0,0,1]])

# 树
t0=time.perf_counter(); tree=cKDTree(mpts); tb=(time.perf_counter()-t0)*1000
print(f"map={len(mpts)} tree={tb:.0f}ms")

r=np.loadtxt(os.path.join(MAP_DIR,"lidar_poses.txt"))
ts,tvec,qq=r[:,0],r[:,1:4],r[:,4:8]; tr=ts-ts[0]
cs_t=[CubicSpline(tr,tvec[:,i]) for i in range(3)]
rv=Rot.from_quat(qq).as_rotvec(); cs_r=[CubicSpline(tr,rv[:,i]) for i in range(3)]

# 取多帧（不只一帧，避免偶然）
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

def pose_at(tk):
    T=np.eye(4); T[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); T[:3,3]=[c(tk) for c in cs_t]; return T
def vel_at(tk,e=0.01):
    tk=np.clip(tk,e,tr[-1]-e)
    return (np.array([c(tk+e) for c in cs_t])-np.array([c(tk-e) for c in cs_t]))/(2*e)

print(f"\nframes={len(frames)}")

# ---- 1) 单次耗时 + 大偏移真实恢复率 ----
print("\n"+"="*72)
print("### 权威 ICP：单次耗时 与 大偏移真实恢复率（4 帧 x 每帧）")
print("="*72)
print(f"{'frame':>6s} {'npts':>6s} {'base_ms':>8s} {'base_err':>9s} " + " ".join(f"off{o:.1f}" for o in (0.5,1.0,1.5,2.0)))
times=[]; rec_stats={0.5:[],1.0:[],1.5:[],2.0:[]}
for tk,xyz_w in frames:
    Tk=pose_at(tk)
    src=(Tk[:3,:3].T@(xyz_w-Tk[:3,3]).T).T
    if len(src)>2200: src=src[::max(1,len(src)//2200)]
    v=vel_at(tk); hd=v[:2]/np.linalg.norm(v[:2]); hd3=np.array([hd[0],hd[1],0.0])
    t0=time.perf_counter(); Tb=icp(src,tree,Tk.copy()); dt_ms=(time.perf_counter()-t0)*1000
    times.append(dt_ms)
    be=np.linalg.norm((Tb@np.linalg.inv(Tk))[:3,3])
    row=[]
    for off in (0.5,1.0,1.5,2.0):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+hd3*off
        To=icp(src,tree,T0)
        e=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
        ok = e<0.15
        rec_stats[off].append(ok)
        row.append(f"{'Y' if ok else 'n'}/{e:.2f}")
    print(f"{tk:6.0f} {len(src):6d} {dt_ms:8.1f} {be:9.3f} " + " ".join(f"{x:8s}" for x in row))
print(f"\n单次 ICP med={np.median(times):.1f}ms")
for off in (0.5,1.0,1.5,2.0):
    print(f"  偏移 {off:.1f}m 恢复率: {np.mean(rec_stats[off])*100:.0f}%")

# ---- 2) uncertainty-weighted：放宽 max_dist 能否把大偏移吃进来 ----
print("\n"+"="*72)
print("### 不确定性加权思路：放宽 max_dist（覆盖 v*dt 的位移不确定性）")
print("="*72)
tk,xyz_w=frames[1]; Tk=pose_at(tk)
src=(Tk[:3,:3].T@(xyz_w-Tk[:3,3]).T).T
if len(src)>2200: src=src[::max(1,len(src)//2200)]
v=vel_at(tk); hd=v[:2]/np.linalg.norm(v[:2]); hd3=np.array([hd[0],hd[1],0.0])
print(f"frame tk={tk:.0f} src={len(src)}")
print(f"{'max_dist':>9s} {'off':>4s} {'err':>7s} {'ok':>3s} {'ms':>7s}")
for md in (0.6, 1.0, 1.5, 2.0, 3.0):
    for off in (0.0, 0.5, 1.0, 1.5):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+hd3*off
        t0=time.perf_counter(); To=icp(src,tree,T0,max_dist=md); ms=(time.perf_counter()-t0)*1000
        e=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
        print(f"{md:9.1f} {off:4.1f} {e:7.3f} {'Y' if e<0.15 else 'n':>3s} {ms:7.1f}")
