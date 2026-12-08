#!/usr/bin/env python3
"""A3 终局：把"单次不确定性加权配准"的真实成本拆开，给出可写进论文的数。

要解决上一轮的自相矛盾：query 测得 6.35ms，但 19 iter 的 ICP 只有 50ms
（6.35*19=121 > 50）。必须在 ICP 循环内部逐段计时，得到诚实的分解。

同时测：
  1) 每次迭代的 query / 求解 / 其它 三段耗时
  2) 迭代上限 5..30 对"从 0.5/1.0m 偏移收敛"的影响（决定能否砍迭代）
  3) 体素图 0.1/0.2 + workers=-1 的最终单帧成本
  4) 交付一个"单帧 = 一次 ICP"的端到端预算数
"""
import numpy as np, os, time, rosbag
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR="map/loc_robust_1123_222906"; CACHE="experiments/a4/map_normals_robust.npz"; BAG="loc_robust.bag"
z=np.load(CACHE); mpts,mnrm=z["pts"],z["nrm"]

def rodrigues(w):
    th=np.linalg.norm(w)
    if th<1e-12: return np.eye(3)
    k=w/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp_prof(src, tree, mp, mn, T0, max_dist=0.6, iters=30, tol=1e-4):
    """返回 T, 以及累计的 query_ms / solve_ms / iters"""
    R,t=T0[:3,:3].copy(),T0[:3,3].copy()
    tq=tsv=0.0; nit=0
    for _ in range(iters):
        nit+=1
        p=(R@src.T).T+t
        a=time.perf_counter(); d,idx=tree.query(p,workers=-1); tq+=time.perf_counter()-a
        mask=d<max_dist
        if mask.sum()<30: break
        a=time.perf_counter()
        q,n,pp=mp[idx[mask]],mn[idx[mask]],p[mask]
        J=np.zeros((len(pp),6)); J[:,:3]=np.cross(pp,n); J[:,3:]=n
        b=np.einsum("ij,ij->i",n,(q-pp))
        xa,*_=np.linalg.lstsq(J,b,rcond=1e-6)
        R=rodrigues(xa[:3])@R; t=t+xa[3:]
        tsv+=time.perf_counter()-a
        if np.linalg.norm(xa)<tol: break
    T=np.vstack([np.hstack([R,t.reshape(3,1)]),[0,0,0,1]])
    return T,(tq*1000,tsv*1000,nit)

def vox(P,v):
    if v<=0: return P
    key=np.floor(P/v).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True); return P[ui]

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
    if i in (200,300,400,500):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        raw=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()

# 地图体素版本
maps={}
for v in (0.0,0.1,0.2):
    if v==0: maps[v]=(mpts,mnrm,cKDTree(mpts))
    else:
        key=np.floor(mpts/v).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True)
        maps[v]=(mpts[ui],mnrm[ui],cKDTree(mpts[ui]))

tk0,xyz0=frames[1]; Tk0=pose_at(tk0)
src0=vox((Tk0[:3,:3].T@(xyz0-Tk0[:3,3]).T).T,0.08)
print(f"frame={tk0:.0f} src={len(src0)}")

# ===== 1) 逐段分解（多次重复取中位）=====
print("\n"+"="*74); print("### 1. ICP 逐段耗时分解（5 次重复取中位）"); print("="*74)
print(f"{'map':>8s} {'iters':>5s} {'query_ms':>9s} {'solve_ms':>9s} {'total_ms':>9s} {'base_err':>9s}")
for v in (0.0,0.1,0.2):
    mp,mn,tr_=maps[v]
    icp_prof(src0,tr_,mp,mn,Tk0.copy())  # warm
    rows=[]
    for _ in range(5):
        t0=time.perf_counter(); T,(tq,tsv,nit)=icp_prof(src0,tr_,mp,mn,Tk0.copy()); tt=(time.perf_counter()-t0)*1000
        rows.append((tq,tsv,tt,nit,np.linalg.norm((T@np.linalg.inv(Tk0))[:3,3])))
    a=np.array(rows); m=np.median(a,0)
    print(f"{('full' if v==0 else f'vox{v}'):>8s} {int(m[3]):5d} {m[0]:9.2f} {m[1]:9.2f} {m[2]:9.2f} {m[4]:9.4f}")

# ===== 2) 迭代上限 vs 从偏移收敛 =====
print("\n"+"="*74); print("### 2. 迭代上限对收敛的影响（vox0.1 图，4 帧 x 偏移 0.5/1.0m）"); print("="*74)
mp,mn,tr_=maps[0.1]
print(f"{'frame':>6s} {'off':>5s} " + " ".join(f"it{it:<4d}" for it in (5,10,15,20,30)))
for tk,xyz in frames:
    Tk=pose_at(tk); src=vox((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.08); 
    if len(src)<200: continue
    vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
    for off in (0.5,1.0):
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        cells=[]
        for itcap in (5,10,15,20,30):
            T,_=icp_prof(src,tr_,mp,mn,T0.copy(),iters=itcap)
            e=np.linalg.norm((T@np.linalg.inv(Tk))[:3,3])
            cells.append(f"{e:.2f}{'*' if e<0.15 else ' '}")
        print(f"{tk:6.0f} {off:5.1f} " + " ".join(f"{c:<5s}" for c in cells))

# ===== 3) 端到端：单帧一次 ICP 的总成本（含 src 预处理）=====
print("\n"+"="*74); print("### 3. 端到端：单帧一次配准总成本（含点云抽取+体素+ICP）"); print("="*74)
mp,mn,tr_=maps[0.1]
tot=[]
for rep in range(5):
    t0=time.perf_counter()
    src=vox((Tk0[:3,:3].T@(xyz0-Tk0[:3,3]).T).T,0.08)   # 抽点+变换+体素
    T,_=icp_prof(src,tr_,mp,mn,Tk0.copy(),iters=20)
    tot.append((time.perf_counter()-t0)*1000)
print(f"  端到端 med={np.median(tot):.1f}ms  min={min(tot):.1f}  max={max(tot):.1f}  (10Hz 预算 100ms)")
print(f"  若配准频率 10Hz -> CPU 占用 {np.median(tot):.0f}% 单核")
