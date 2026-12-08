#!/usr/bin/env python3
"""A3 部署版：完全按地图本地化节点的真实参数测实时性。

线上参数（map_localizer.py）：
  voxel(map)=0.25  scan_voxel=0.25  max_dist 粗=1.0 细=0.4
  multiscale_align = 粗(1.0,15) + 中(1.0) + 细(0.4,30)
  point_to_plane 手写 numpy，tree.query 无 workers（线上即单线程）

这里测两种：
  (a) 线上原样：单线程 query（与部署一致）
  (b) 改进版：workers=-1（同一算法，只换调度），看能省多少
输出：单次配准耗时、基线精度、0.5/1.0m 恢复率、由此推 K 次多假设成本。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
MAP_PCD=os.path.join(MAP_DIR,"all_downsampled_points.pcd")

print("读地图 + 0.25 体素降采样（线上配置）...", flush=True)
raw=ML.read_pcd_xyz(MAP_PCD)
mp=ML.voxel_downsample(raw,0.25)
print(f"raw={len(raw)} -> vox0.25={len(mp)}", flush=True)
mn,_=ML.estimate_features(mp,k=10)
t0=time.perf_counter(); tree=cKDTree(mp); tb=(time.perf_counter()-t0)*1000
print(f"tree build={tb:.0f}ms", flush=True)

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
    if i in (60,150,240,330,420,510,600):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        rb=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([rb["x"],rb["y"],rb["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()
print(f"frames={len(frames)}", flush=True)

mp_,mn_,tree_ = mp, mn, tree
def icp_w(src,T0,max_dist,iters,tol=1e-4):
    """与线上 point_to_plane 相同，但 query 用 workers=-1"""
    R,t=T0[:3,:3].copy(),T0[:3,3].copy()
    for _ in range(iters):
        p=(R@src.T).T+t; d,idx=tree_.query(p,workers=-1)
        mask=d<max_dist
        if mask.sum()<30: break
        q,n,pp=mp_[idx[mask]],mn_[idx[mask]],p[mask]
        J=np.zeros((len(pp),6)); J[:,:3]=np.cross(pp,n); J[:,3:]=n
        b=np.einsum("ij,ij->i",n,(q-pp))
        xa,*_=np.linalg.lstsq(J,b,rcond=1e-6)
        a=np.linalg.norm(xa[:3])
        if a<1e-12: break
        k=xa[:3]/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
        R=(np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K))@R; t=t+xa[3:]
        if np.linalg.norm(xa)<tol: break
    return np.vstack([np.hstack([R,t.reshape(3,1)]),[0,0,0,1]])

print("\n"+"="*84)
print("### 1. 单次配准：线上原样(单线程) vs workers=-1（map vox0.25, scan vox0.25）")
print("="*84)
print(f"{'frame':>6s} {'nsrc':>5s} {'1线程ms':>8s} {'多线程ms':>9s} {'base_err':>9s} {'加速':>6s}")
t1s=[];tms=[]
for tk,xyz in frames:
    Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.25)
    if len(src)<100: continue
    # 线上原样
    tt=[]
    for _ in range(3):
        t0=time.perf_counter()
        Tb,_,_=ML.point_to_plane(src,mp_,mn_,tree_,Tk.copy(),max_dist=0.4,iters=30)
        tt.append((time.perf_counter()-t0)*1000)
    a1=np.median(tt); t1s.append(a1)
    tt=[]
    for _ in range(3):
        t0=time.perf_counter(); Tb2=icp_w(src,Tk.copy(),0.4,30); tt.append((time.perf_counter()-t0)*1000)
    am=np.median(tt); tms.append(am)
    e=np.linalg.norm((Tb@np.linalg.inv(Tk))[:3,3])
    print(f"{tk:6.0f} {len(src):5d} {a1:8.2f} {am:9.2f} {e:9.4f} {a1/am:5.1f}x")
print(f"  中位: 单线程={np.median(t1s):.2f}ms  workers=-1={np.median(tms):.2f}ms")

print("\n"+"="*84)
print("### 2. 恢复率（部署配置, workers=-1, src vox0.25, map vox0.25, md0.4）")
print("="*84)
rec={o:[] for o in (0.0,0.5,1.0,1.5,2.0)}
for tk,xyz in frames:
    Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.25)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
    if sp<0.5: continue
    h=vv[:2]/sp; h3=np.array([h[0],h[1],0.0])
    for off in rec:
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        To=icp_w(src,T0,0.4,30); e=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
        rec[off].append(e<0.15)
print("  恢复率: " + "  ".join(f"{o:.1f}m={np.mean(v)*100:3.0f}% (n={len(v)})" for o,v in rec.items()))

print("\n"+"="*84)
print("### 3. 多假设 K 次真实成本（部署配置, workers=-1, 间距由 0.5m 盆地定）")
print("="*84)
tk,xyz=frames[len(frames)//2]; Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.25)
vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
print(f"  frame={tk:.0f} nsrc={len(src)}")
for K in (1,3,5,9,15):
    t0=time.perf_counter()
    for k in range(K):
        T0=Tk.copy(); off=((k+1)//2)*0.5*(1 if k%2==0 else -1); T0[:3,3]=T0[:3,3]+h3*off
        _=icp_w(src,T0,0.4,30)
    tot=(time.perf_counter()-t0)*1000
    print(f"  K={K:2d} 总={tot:7.1f}ms 每ICP={tot/K:6.2f}ms 占10Hz={tot:5.0f}%")

json.dump(dict(map_pts=len(mp), t_single_thread_med=float(np.median(t1s)),
               t_workers_med=float(np.median(tms)),
               rec={str(k):float(np.mean(v)) for k,v in rec.items()}),
          open("experiments/a3/a3_deploy.json","w"), indent=1)
print("\n-> experiments/a3/a3_deploy.json")
