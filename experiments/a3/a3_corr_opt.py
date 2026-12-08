#!/usr/bin/env python3
"""correlative 搜索的算力优化：把 1.4s 压到实时，同时保住 100% 命中。

1.4s 的构成：range3.0/step0.5 => 13x13 网格 x 5 yaw = 845 个候选，
每个都要 query 400 点打 3.35M 点树的最近邻（单线程）。

优化手段（都可在线用）：
  A. 用 vox0.25 图做搜索（1.4M 点）—— 种子不需要 1cm 精度，fine ICP 会修正
  B. workers=-1 并行 query
  C. 粗到细：step 1.0 粗搜定位 -> 局部 step 0.25 细搜
  D. 减少 src 点数（打分用 200 点足够）
  E. 单次 query 同时查多个候选？(用 tree.query 批量)
输出：每种配置的 (耗时, 命中率, 偏移覆盖)，选一个实时可用的。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
raw=ML.read_pcd_xyz(os.path.join(MAP_DIR,"all_downsampled_points.pcd"))
mp25=ML.voxel_downsample(raw,0.25); mn25,_=ML.estimate_features(mp25,k=10); tree25=cKDTree(mp25)
mp10=ML.voxel_downsample(raw,0.10); mn10,_=ML.estimate_features(mp10,k=10); tree10=cKDTree(mp10)
print(f"map vox0.25={len(mp25)} vox0.10={len(mp10)}", flush=True)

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

def score_batch(tree, src, T_base, cands, sigma=0.5, workers=-1, nscore=200):
    """一次性对多个候选打分：把 src 点堆叠成 (C*M,3) 一次 query。
    cands: (C,3) 的 [dx,dy,dyaw]"""
    s = src[::max(1,len(src)//nscore)][:nscore]
    C=len(cands); M=len(s)
    best=(-1e18,None)
    for c in range(C):
        dx,dy,dyaw=cands[c]
        T=ML.compose(ML.T_from_rt(ML.rot_z(dyaw),[dx,dy,0.0]), T_base)
        p=ML.transform_pts(T, s)
        d,_=tree.query(p,workers=workers)
        sc=float(np.exp(-(d*d)/(sigma*sigma)).sum())
        if sc>best[0]: best=(sc,(dx,dy,dyaw))
    return best

def two_stage(tree, src, T0, coarse_rng=3.0, coarse_step=1.0, fine_rng=1.0, fine_step=0.25,
              yaw_rng=6.0, yaw_step=3.0, sigma=0.5, workers=-1):
    # 粗
    xs=np.arange(-coarse_rng,coarse_rng+1e-9,coarse_step)
    ys=xs; yaws=np.arange(-yaw_rng,yaw_rng+1e-9,yaw_step)
    cands=[(dx,dy,dyaw) for dx in xs for dy in ys for dyaw in yaws]
    sc,bc=score_batch(tree,src,T0,cands,sigma,workers)
    Tb=ML.compose(ML.T_from_rt(ML.rot_z(bc[2]),[bc[0],bc[1],0.0]),T0)
    # 细
    xs=np.arange(-fine_rng,fine_rng+1e-9,fine_step)
    ys=xs; yaws=np.arange(-3.0,3.0+1e-9,1.5)
    cands=[(dx,dy,dyaw) for dx in xs for dy in ys for dyaw in yaws]
    sc2,bc2=score_batch(tree,src,Tb,cands,sigma,workers)
    Tf=ML.compose(ML.T_from_rt(ML.rot_z(bc2[2]),[bc2[0],bc2[1],0.0]),Tb)
    return Tf,sc2

def prep(tk,xyz,vox=0.10):
    Tk=pose_at(tk); src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,vox)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2]); h=vv[:2]/sp if sp>1e-6 else np.array([1.,0.])
    return Tk,src,np.array([h[0],h[1],0.0]),sp

print("\n"+"="*92)
print("### 优化 correlative：两阶段 + vox0.25 图 + workers=-1，扫 offsets")
print("="*92)
print(f"{'off':>4s} {'corr_ms':>8s} {'hit<0.5m':>9s} | {'+fine_ms':>8s} {'fine_ok<0.15':>12s} {'total_ms':>9s}")
for off in (0.0,0.5,1.0,1.5,2.0,2.5):
    tcs=[];hits=[];oks=[];tfs=[];tots=[]
    for tk,xyz in frames:
        Tk,src,h3,sp=prep(tk,xyz,0.10)
        if len(src)<150 or sp<0.5: continue
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        t0=time.perf_counter()
        Tf,sc=two_stage(tree25,src,T0)
        tcs.append((time.perf_counter()-t0)*1000)
        hits.append(np.linalg.norm((Tf@np.linalg.inv(Tk))[:3,3])<0.5)
        t0=time.perf_counter()
        Tfin,_,_=ML.point_to_plane(src,mp10,mn10,tree10,Tf,max_dist=0.4,iters=30)
        tfs.append((time.perf_counter()-t0)*1000)
        oks.append(np.linalg.norm((Tfin@np.linalg.inv(Tk))[:3,3])<0.15)
    if not tcs: continue
    print(f"{off:4.1f} {np.median(tcs):8.1f} {np.mean(hits)*100:8.0f}% | "
          f"{np.median(tfs):8.1f} {np.mean(oks)*100:11.0f}% {np.median(tcs)+np.median(tfs):9.1f}")

# 粗阶段单独成本（最坏路径）
print("\n### 粗阶段候选数 = 7x7x5 = 245 次 query(200点)；细阶段 9x9x5=405 次")
print("  说明：单查询成本 = query(200 点 vs 1.4M 树, workers=-1)")
src=frames[2][1]; Tk=pose_at(frames[2][0]); src=ML.voxel_downsample(src,0.10)
s=src[::max(1,len(src)//200)][:200]
tree25.query(s,workers=-1)
t0=time.perf_counter()
for _ in range(100): tree25.query(s,workers=-1)
print(f"  单次 query(200pts): {(time.perf_counter()-t0)/100*1000:.3f} ms")
print(f"  -> 粗 245 次 ≈ {245*(time.perf_counter()-t0)/100*1000:.0f} ms, 细 405 次 ≈ {405*(time.perf_counter()-t0)/100*1000:.0f} ms")
