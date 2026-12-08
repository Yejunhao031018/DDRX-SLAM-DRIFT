#!/usr/bin/env python3
"""决定性优化：把 650 个候选的 src 点【堆成一次 query】。

之前每次候选单独 tree.query(200点)=2.3ms，650次=1.5s。
scipy 的 query 支持一次查很多点，开销近似"点数"而非"调用次数"。
检验：一次 query (C*M 点) 会比 C 次快多少，以及能否保持命中率。
"""
import numpy as np, os, sys, time, rosbag
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
raw=ML.read_pcd_xyz(os.path.join(MAP_DIR,"all_downsampled_points.pcd"))
mp25=ML.voxel_downsample(raw,0.25); tree25=cKDTree(mp25)
mp05=ML.voxel_downsample(raw,0.50); tree05=cKDTree(mp05)
mp10=ML.voxel_downsample(raw,0.10); mn10,_=ML.estimate_features(mp10,k=10); tree10=cKDTree(mp10)
print(f"map vox0.25={len(mp25)} vox0.50={len(mp05)}", flush=True)

r=np.loadtxt(os.path.join(MAP_DIR,"lidar_poses.txt"))
ts_,tvec,qq=r[:,0],r[:,1:4],r[:,4:8]; tr=ts_-ts_[0]
cs_t=[CubicSpline(tr,tvec[:,i]) for i in range(3)]
rv=Rot.from_quat(qq).as_rotvec(); cs_r=[CubicSpline(tr,rv[:,i]) for i in range(3)]
def pose_at(tk):
    T=np.eye(4); T[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); T[:3,3]=[c(tk) for c in cs_t]; return T
def vel_at(tk,e=0.01):
    tk=np.clip(tk,e,tr[-1]-e); return (np.array([c(tk+e) for c in cs_t])-np.array([c(tk-e) for c in cs_t]))/(2*e)

# 先测 batched query 的规模-成本曲线
print("\n### batched query 规模-成本")
tk0=None
bg=rosbag.Bag(BAG); i=0
for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
    if i==240:
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        rb=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([rb["x"],rb["y"],rb["z"]],1).astype(np.float64); xyz=xyz[np.isfinite(xyz).all(1)]
        tk0=m.header.stamp.to_sec()-ts_[0]; xyz0=xyz; break
    i+=1
bg.close()
Tk0=pose_at(tk0)
src=ML.voxel_downsample((Tk0[:3,:3].T@(xyz0-Tk0[:3,3]).T).T,0.10)
s=src[::max(1,len(src)//200)][:200]
print(f"src score pts={len(s)}")
for C in (245, 650, 1000, 2000, 5000):
    P=np.tile(s,(C,1))
    tree25.query(P[:min(len(P),5000)],workers=-1)  # warm
    t0=time.perf_counter(); tree25.query(P,workers=-1); ms=(time.perf_counter()-t0)*1000
    print(f"  C={C:5d} pts={len(P):7d}  single batched query = {ms:7.2f} ms  ({ms/C*1000:.1f} us/cand)")

# ==== 用 batched 实现完整搜索 ====
def search_batched(tree, src, T0, rng, step, yaw_rng, yaw_step, sigma=0.5, nscore=200):
    """在一次 query 里给所有候选打分。

    关键：候选变换是 compose(T_delta, T0)，即先把 src 变到世界系，
    再在世界系里绕 z 旋转 + 平移。之前漏了 T0 那一步，导致命中率 0。
    """
    s = src[::max(1, len(src)//nscore)][:nscore]; M = len(s)
    p0 = (T0[:3,:3] @ s.T).T + T0[:3,3]          # 世界系
    xs = np.arange(-rng, rng+1e-9, step)
    yaws = np.arange(-yaw_rng, yaw_rng+1e-9, yaw_step)
    cands = [(dx,dy,dyaw) for dx in xs for dy in xs for dyaw in yaws]
    C = len(cands)
    P = np.empty((C*M, 3))
    cs = np.array([np.cos(np.radians(c[2])) for c in cands])
    sn = np.array([np.sin(np.radians(c[2])) for c in cands])
    dxs = np.array([c[0] for c in cands]); dys = np.array([c[1] for c in cands])
    # p_world 的 z 不变；x,y 做 2D 旋转后加平移
    x0 = np.tile(p0[:,0], C); y0 = np.tile(p0[:,1], C); z0 = np.tile(p0[:,2], C)
    cx = np.repeat(cs, M); sx = np.repeat(sn, M)
    ddx = np.repeat(dxs, M); ddy = np.repeat(dys, M)
    P[:,0] = x0*cx - y0*sx + ddx
    P[:,1] = x0*sx + y0*cx + ddy
    P[:,2] = z0
    d,_ = tree.query(P, workers=-1)
    sc = np.exp(-(d*d)/(sigma*sigma)).reshape(C, M).sum(1)
    b = int(np.argmax(sc))
    return cands[b], sc, cands

def two_stage_batched(tree, src, T0, c_rng=3.0,c_step=1.0, f_rng=1.0,f_step=0.25,
                      yaw_rng=6.0,yaw_step=3.0, sigma=0.5):
    (dx,dy,dyaw),_,_=search_batched(tree,src,T0,c_rng,c_step,yaw_rng,yaw_step,sigma)
    Tb=ML.compose(ML.T_from_rt(ML.rot_z(dyaw),[dx,dy,0.0]),T0)
    (dx2,dy2,dyaw2),_,_=search_batched(tree,src,Tb,f_rng,f_step,min(yaw_rng,3.0),min(yaw_step,1.5),sigma)
    Tf=ML.compose(ML.T_from_rt(ML.rot_z(dyaw2),[dx2,dy2,0.0]),Tb)
    return Tf

print("\n"+"="*92)
print("### batched 两阶段搜索：耗时 + 命中率（树=vox0.50 做搜索）")
print("="*92)
def prep(tk,xyz):
    Tk=pose_at(tk); sr=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.10)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2]); h=vv[:2]/sp if sp>1e-6 else np.array([1.,0.])
    return Tk,sr,np.array([h[0],h[1],0.0]),sp

bg=rosbag.Bag(BAG); frames=[]; i=0
for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
    if i in (60,150,240,330,420,510,600,690):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        rb=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([rb["x"],rb["y"],rb["z"]],1).astype(np.float64); xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()

print(f"{'off':>4s} {'corr_ms':>8s} {'hit<0.5':>8s} {'+fine_ms':>8s} {'ok<0.15':>8s} {'total_ms':>9s}")
for off in (0.0,0.5,1.0,1.5,2.0,2.5):
    tcs=[];hits=[];oks=[];tfs=[]
    for tk,xyz in frames:
        Tk,src,h3,sp=prep(tk,xyz)
        if len(src)<150 or sp<0.5: continue
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        t0=time.perf_counter(); Tf=two_stage_batched(tree05,src,T0); tcs.append((time.perf_counter()-t0)*1000)
        hits.append(np.linalg.norm((Tf@np.linalg.inv(Tk))[:3,3])<0.5)
        t0=time.perf_counter()
        Tfin,_,_=ML.point_to_plane(src,mp10,mn10,tree10,Tf,max_dist=0.4,iters=30)
        tfs.append((time.perf_counter()-t0)*1000)
        oks.append(np.linalg.norm((Tfin@np.linalg.inv(Tk))[:3,3])<0.15)
    if not tcs: continue
    print(f"{off:4.1f} {np.median(tcs):8.1f} {np.mean(hits)*100:7.0f}% {np.median(tfs):8.1f} "
          f"{np.mean(oks)*100:7.0f}% {np.median(tcs)+np.median(tfs):9.1f}")

# 单查询对比：batched vs loop
print("\n### 验证：batched 一次 vs 循环 245 次（同一批候选）")
s2=src[::max(1,len(src)//200)][:200]; M=len(s2)
xs=np.arange(-3,3.01,1.0); yaws=np.arange(-6,6.01,3.0)
cands=[(dx,dy,dy) for dx in xs for dy in xs for dy in yaws]
C=len(cands)
P=np.empty((C*M,3))
for c,(dx,dy,dyaw) in enumerate(cands):
    a=np.radians(dyaw); ca,sa=np.cos(a),np.sin(a)
    P[c*M:(c+1)*M,0]=s2[:,0]*ca-s2[:,1]*sa+dx; P[c*M:(c+1)*M,1]=s2[:,0]*sa+s2[:,1]*ca+dy; P[c*M:(c+1)*M,2]=s2[:,2]
t0=time.perf_counter(); tree05.query(P,workers=-1); t_batch=(time.perf_counter()-t0)*1000
t0=time.perf_counter()
for (dx,dy,dyaw) in cands:
    pp=P[:M]  # 近似
    tree05.query(pp,workers=-1)
t_loop=(time.perf_counter()-t0)*1000
print(f"  C={C}: batched={t_batch:.1f}ms  loop={t_loop:.1f}ms  加速={t_loop/t_batch:.1f}x")
