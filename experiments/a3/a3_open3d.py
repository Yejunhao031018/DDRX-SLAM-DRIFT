#!/usr/bin/env python3
"""A3 权威版：用线上真实实现 Open3D ICP（C++ 内核）测实时性。

关键：map_localizer.py 实际调用 open3d_align（point-to-plane, C++ 多线程），
而不是手写 numpy ICP。之前 45-84ms 的数是手写版，会被审稿人质疑。
本脚本直接 import 线上模块的 open3d_align，测：
  1) 单次 ICP 耗时（全图 / 体素图）
  2) 大偏移恢复能力（这才是盆地）
  3) 多假设 K 次的真实成本（若 K 仍可行，则之前"不可行"的结论要翻案）
"""
import numpy as np, os, sys, time, rosbag
sys.path.insert(0, "src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import open3d as o3d
from map_localizer import open3d_align, open3d_multiscale_align

MAP_DIR="map/loc_robust_1123_222906"; CACHE="experiments/a4/map_normals_robust.npz"; BAG="loc_robust.bag"
z=np.load(CACHE); mpts,mnrm=z["pts"],z["nrm"]
print(f"open3d {o3d.__version__}  map={len(mpts)}", flush=True)

def vox_pts(P,v):
    key=np.floor(P/v).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True); return ui

r=np.loadtxt(os.path.join(MAP_DIR,"lidar_poses.txt"))
ts_,tvec,qq=r[:,0],r[:,1:4],r[:,4:8]; tr=ts_-ts_[0]
cs_t=[CubicSpline(tr,tvec[:,i]) for i in range(3)]
rv=Rot.from_quat(qq).as_rotvec(); cs_r=[CubicSpline(tr,rv[:,i]) for i in range(3)]
def pose_at(tk):
    T=np.eye(4); T[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); T[:3,3]=[c(tk) for c in cs_t]; return T
def vel_at(tk,e=0.01):
    tk=np.clip(tk,e,tr[-1]-e); return (np.array([c(tk+e) for c in cs_t])-np.array([c(tk-e) for c in cs_t]))/(2*e)

bg=rosbag.Bag(BAG); frames=[]; i=0
for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
    if i in (150,300,450,600):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        raw=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()
print(f"frames={len(frames)}")

# 地图两份：全图 / 0.1 体素
ui=vox_pts(mpts,0.1)
M_full=(mpts,mnrm); M_v10=(mpts[ui],mnrm[ui])

tk0,xyz0=frames[1]; Tk0=pose_at(tk0)
src0=(Tk0[:3,:3].T@(xyz0-Tk0[:3,3]).T).T
ui2=vox_pts(src0,0.08); src0d=src0[ui2]
print(f"frame={tk0:.0f} src={len(src0)} -> vox0.08={len(src0d)}")

# ===== 1. 单次 ICP 耗时 =====
print("\n"+"="*74); print("### 1. Open3D point-to-plane 单次 ICP 耗时"); print("="*74)
print(f"{'src':>8s} {'map':>9s} {'md':>4s} {'it':>3s} {'ms':>8s} {'fitness':>8s} {'rmse':>7s} {'err':>7s}")
for sname,src in [("raw3858",src0),("vox0.08",src0d)]:
    for mname,(mp,mn) in [("full3.3M",M_full),("vox0.1",M_v10)]:
        for md,it in [(0.4,50),(0.5,30)]:
            open3d_align(src[:500],mp,mn,Tk0.copy(),max_dist=md,iters=5)  # warm
            ts_=[]
            for _ in range(5):
                t0=time.perf_counter(); T,fit,rms=open3d_align(src,mp,mn,Tk0.copy(),max_dist=md,iters=it); ts_.append((time.perf_counter()-t0)*1000)
            e=np.linalg.norm((T@np.linalg.inv(Tk0))[:3,3])
            print(f"{sname:>8s} {mname:>9s} {md:4.1f} {it:3d} {np.median(ts_):8.2f} {fit:8.3f} {rms:7.4f} {e:7.4f}")

# ===== 2. 大偏移恢复（盆地本体）=====
print("\n"+"="*74); print("### 2. Open3D 大偏移恢复率（vox0.1 地图, vox0.08 src, md=0.5 it=30）"); print("="*74)
mp,mn=M_v10
print(f"{'frame':>6s} {'n':>5s} {'off':>5s} {'err':>7s} {'ok':>3s} {'ms':>7s} {'fitness':>8s}")
rec={o:[] for o in (0.0,0.5,1.0,1.5,2.0)}
for tk,xyz in frames:
    Tk=pose_at(tk); src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T
    src=src[vox_pts(src,0.08)]
    vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
    for off in (0.0,0.5,1.0,1.5,2.0):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        t0=time.perf_counter(); T,fit,rms=open3d_align(src,mp,mn,T0,max_dist=0.5,iters=30); ms=(time.perf_counter()-t0)*1000
        e=np.linalg.norm((T@np.linalg.inv(Tk))[:3,3]); ok=e<0.15
        rec[off].append(ok)
        print(f"{tk:6.0f} {len(src):5d} {off:5.1f} {e:7.3f} {'Y' if ok else 'n':>3s} {ms:7.1f} {fit:8.3f}")
print("  恢复率: " + "  ".join(f"{o:.1f}m={np.mean(rec[o])*100:.0f}%" for o in rec))

# ===== 3. 多假设 K 次总成本（Open3D）=====
print("\n"+"="*74); print("### 3. K 次种子（沿航向 0.2m 间距）Open3D 总成本"); print("="*74)
tk,xyz=frames[1]; Tk=pose_at(tk); src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T; src=src[vox_pts(src,0.08)]
vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
for K in (1,4,8,16,27):
    t0=time.perf_counter()
    for k in range(K):
        T0=Tk.copy(); off=((k+1)//2)*0.2*(1 if k%2==0 else -1); T0[:3,3]=T0[:3,3]+h3*off
        _=open3d_align(src,mp,mn,T0,max_dist=0.5,iters=30)
    tot=(time.perf_counter()-t0)*1000
    print(f"  K={K:3d} 总={tot:7.1f}ms  每ICP={tot/K:6.2f}ms  占10Hz={tot:5.0f}%")
