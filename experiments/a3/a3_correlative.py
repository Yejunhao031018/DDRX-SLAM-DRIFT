#!/usr/bin/env python3
"""关键实验：线上的 correlative_align（距离场暴力搜索）能否吃下延迟位移？

背景（今天已确立）：
  * ICP 从 >=1.0m 偏移经常掉进错极小（盆地 ~1m）
  * K 次 ICP 多假设太慢（每次 30-80ms）
  * 但线上已有 correlative_align：在 (x,y,yaw) 窗口用距离场似然打分暴力搜，
    不做梯度下降 -> 不会掉极小。它是"廉价打分"路线。

本实验测：
  1) 大偏移下 correlative 搜索给出的种子是否落在正确盆地（off 到 0 附近）
     对比：直接 ICP 从同样偏移出发的恢复率
  2) correlative 单独耗时
  3) correlative + 单次 fine ICP 的端到端耗时与精度
  4) 搜索窗口 range（1/2/3m）对成功率与成本的影响

用法: a3_correlative.py
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
MAP_PCD=os.path.join(MAP_DIR,"all_downsampled_points.pcd")

print("读地图 + 0.25 体素（线上配置）...", flush=True)
raw=ML.read_pcd_xyz(MAP_PCD); mp=ML.voxel_downsample(raw,0.25)
mn,_=ML.estimate_features(mp,k=10)
tree=cKDTree(mp)
print(f"map vox0.25={len(mp)}", flush=True)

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

# ===== 1) correlative 单独：大偏移下找种子是否准 + 耗时 =====
print("\n"+"="*88)
print("### 1. correlative_align 单次：偏 1.0/1.5/2.0m 时能否找回正确种子（src vox0.25）")
print("="*88)
print(f"{'frame':>6s} {'off':>5s} {'corr_err':>9s} {'score':>20s} {'ms':>7s} | {'+fine_ICP_err':>13s} {'fine_ms':>8s}")
rows=[]
for tk,xyz in frames:
    Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.25)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
    if sp<0.5 or len(src)<150: continue
    h=vv[:2]/sp; h3=np.array([h[0],h[1],0.0])
    for off in (0.0,1.0,1.5,2.0):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        t0=time.perf_counter()
        Tc,score,score0,offv=ML.correlative_align(src,mp,tree,T0,range_m=3.0,step_m=0.5,
                                                   yaw_range_deg=5.0,yaw_step_deg=2.5,sigma=0.5)
        t_corr=(time.perf_counter()-t0)*1000
        ec=np.linalg.norm((Tc@np.linalg.inv(Tk))[:3,3])
        # 再加一次 fine ICP
        t0=time.perf_counter()
        Tf,inl,rms=ML.point_to_plane(src,mp,mn,tree,Tc,max_dist=0.4,iters=30)
        t_fine=(time.perf_counter()-t0)*1000
        ef=np.linalg.norm((Tf@np.linalg.inv(Tk))[:3,3])
        rows.append(dict(tk=tk,off=off,ec=ec,ef=ef,tc=t_corr,tf=t_fine,score=score,score0=score0))
        print(f"{tk:6.0f} {off:5.1f} {ec:9.3f} {score:10.1f}/{score0:9.1f} {t_corr:7.1f} | "
              f"{ef:13.3f} {t_fine:8.1f}")
        break  # 每帧只测 off=1.0 也行，先跑全

print("\n### 汇总：correlative 种子命中率（|corr_err|<0.3m）与 +fine 成功率（<0.15m）")
for off in (0.0,1.0,1.5,2.0):
    sub=[x for x in rows if x["off"]==off]
    if not sub: continue
    hit=np.mean([x["ec"]<0.3 for x in sub])
    ok=np.mean([x["ef"]<0.15 for x in sub])
    print(f"  off={off:.1f}m n={len(sub)}  corr命中={hit*100:3.0f}%  +fine成功={ok*100:3.0f}%  "
          f"corr_ms={np.median([x['tc'] for x in sub]):.1f}  fine_ms={np.median([x['tf'] for x in sub]):.1f}")

# ===== 2) 窗口 range 扫描（成功率 vs 成本）=====
print("\n"+"="*88)
print("### 2. 搜索窗口 range 扫描（off=1.5m 固定，看 range 多大才能覆盖）")
print("="*88)
print(f"{'range':>6s} {'step':>5s} {'ms':>7s} {'corr_err_med':>12s} {'hit<0.3':>8s} {'+fine_ok':>8s}")
for rng,step in [(1.0,0.5),(2.0,0.5),(3.0,0.5),(3.0,0.75)]:
    ecs=[];efs=[];tcs=[]
    for tk,xyz in frames[:5]:
        Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.25)
        vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
        if sp<0.5 or len(src)<150: continue
        h=vv[:2]/sp; h3=np.array([h[0],h[1],0.0])
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*1.5
        t0=time.perf_counter()
        Tc,score,score0,offv=ML.correlative_align(src,mp,tree,T0,range_m=rng,step_m=step,
                                                   yaw_range_deg=5.0,yaw_step_deg=2.5,sigma=0.5)
        tcs.append((time.perf_counter()-t0)*1000)
        ecs.append(np.linalg.norm((Tc@np.linalg.inv(Tk))[:3,3]))
        Tf,_,_=ML.point_to_plane(src,mp,mn,tree,Tc,max_dist=0.4,iters=30)
        efs.append(np.linalg.norm((Tf@np.linalg.inv(Tk))[:3,3]))
    if not ecs: continue
    print(f"{rng:6.1f} {step:5.2f} {np.median(tcs):7.1f} {np.median(ecs):12.3f} "
          f"{np.mean(np.array(ecs)<0.3)*100:7.0f}% {np.mean(np.array(efs)<0.15)*100:7.0f}%")

json.dump(dict(rows=[{k:(float(v) if isinstance(v,(int,float,np.floating)) else v) for k,v in x.items()} for x in rows]),
          open("experiments/a3/a3_correlative.json","w"), indent=1)
print("\n-> experiments/a3/a3_correlative.json")
