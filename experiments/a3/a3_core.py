#!/usr/bin/env python3
"""A3 核心对比（关键实验，务必严谨）：

三件事：
  1) 基线精度：0 偏移时单次 fine ICP 的误差分布（这是所有"成功率"的分母）
     —— 若基线本身就有 0.2m，那"恢复<0.15m"这个判据根本不适用
  2) correlative 种子 + fine ICP：能救 1.0/1.5/2.0m 偏移吗
  3) 纯 fine ICP 从同样偏移出发：对照

必须用【未降采样点云】做精配（0.25 图 + 0.25 扫描 太稀，点对面约束不足）。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
MAP_PCD=os.path.join(MAP_DIR,"all_downsampled_points.pcd")

print("读地图...", flush=True)
raw=ML.read_pcd_xyz(MAP_PCD)
mp25=ML.voxel_downsample(raw,0.25); mn25,_=ML.estimate_features(mp25,k=10); tree25=cKDTree(mp25)
mp10=ML.voxel_downsample(raw,0.10); mn10,_=ML.estimate_features(mp10,k=10); tree10=cKDTree(mp10)
print(f"map: vox0.25={len(mp25)}  vox0.10={len(mp10)}", flush=True)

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
    if i in (60,150,240,330,420,510,600,690):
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

def prep(tk,xyz,vox=0.10):
    Tk=pose_at(tk)
    src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T
    src=ML.voxel_downsample(src,vox)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
    h=vv[:2]/sp if sp>1e-6 else np.array([1.0,0.0])
    return Tk,src,np.array([h[0],h[1],0.0]),sp

# ===== 1) 基线精度 =====
print("\n"+"="*88)
print("### 1. 基线精度：0 偏移、单次 fine ICP（这是分母，必须先看清）")
print("="*88)
print(f"{'frame':>6s} {'nsrc':>5s} {'v':>5s} | {'vox0.10图 err':>13s} {'ms':>7s} | {'vox0.25图 err':>13s} {'ms':>7s}")
base10=[];base25=[]
for tk,xyz in frames:
    Tk,src,h3,sp=prep(tk,xyz,0.10)
    if len(src)<150: continue
    t0=time.perf_counter(); T10,_,_=ML.point_to_plane(src,mp10,mn10,tree10,Tk.copy(),max_dist=0.4,iters=30); m10=(time.perf_counter()-t0)*1000
    e10=np.linalg.norm((T10@np.linalg.inv(Tk))[:3,3]); base10.append(e10)
    t0=time.perf_counter(); T25,_,_=ML.point_to_plane(src,mp25,mn25,tree25,Tk.copy(),max_dist=0.4,iters=30); m25=(time.perf_counter()-t0)*1000
    e25=np.linalg.norm((T25@np.linalg.inv(Tk))[:3,3]); base25.append(e25)
    print(f"{tk:6.0f} {len(src):5d} {sp:5.1f} | {e10:13.4f} {m10:7.1f} | {e25:13.4f} {m25:7.1f}")
print(f"  vox0.10 图: 基线 med={np.median(base10):.4f} p90={np.percentile(base10,90):.4f} max={max(base10):.4f}")
print(f"  vox0.25 图: 基线 med={np.median(base25):.4f} p90={np.percentile(base25,90):.4f} max={max(base25):.4f}")
print(f"  -> 判据阈值 0.15m 相对于基线是否合理: vox0.10 基线超阈 {np.mean(np.array(base10)>0.15)*100:.0f}%")

# ===== 2) 纯 ICP 恢复率 vs correlative+ICP =====
print("\n"+"="*88)
print("### 2. 偏移恢复：纯 ICP  vs  correlative 种子 + ICP（图=vox0.10）")
print("="*88)
print(f"{'off':>4s} | {'纯ICP成功':>9s} {'纯ICP err med':>13s} | {'corr+ICP成功':>11s} {'corr+ICP err med':>15s} {'corr命中':>8s} {'corr_ms':>7s}")
for off in (0.0,0.5,1.0,1.5,2.0):
    pure_ok=[];pure_e=[];cc_ok=[];cc_e=[];hit=[];tc=[]
    for tk,xyz in frames:
        Tk,src,h3,sp=prep(tk,xyz,0.10)
        if len(src)<150 or sp<0.5: continue
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        # 纯 ICP
        Tp,_,_=ML.point_to_plane(src,mp10,mn10,tree10,T0.copy(),max_dist=0.4,iters=30)
        ep=np.linalg.norm((Tp@np.linalg.inv(Tk))[:3,3]); pure_ok.append(ep<0.15); pure_e.append(ep)
        # correlative 种子 + ICP
        t0=time.perf_counter()
        Tc,score,score0,offv=ML.correlative_align(src,mp10,tree10,T0.copy(),
                     range_m=3.0,step_m=0.5,yaw_range_deg=6.0,yaw_step_deg=3.0,sigma=0.5)
        tc.append((time.perf_counter()-t0)*1000)
        ec0=np.linalg.norm((Tc@np.linalg.inv(Tk))[:3,3]); hit.append(ec0<0.5)
        Tf,_,_=ML.point_to_plane(src,mp10,mn10,tree10,Tc,max_dist=0.4,iters=30)
        ef=np.linalg.norm((Tf@np.linalg.inv(Tk))[:3,3]); cc_ok.append(ef<0.15); cc_e.append(ef)
    if not pure_ok: continue
    print(f"{off:4.1f} | {np.mean(pure_ok)*100:8.0f}% {np.median(pure_e):13.3f} | "
          f"{np.mean(cc_ok)*100:10.0f}% {np.median(cc_e):15.3f} {np.mean(hit)*100:7.0f}% {np.median(tc):7.1f}")

json.dump(dict(base10=[float(x) for x in base10], base25=[float(x) for x in base25]),
          open("experiments/a3/a3_base.json","w"), indent=1)
print("\n-> experiments/a3/a3_base.json")
