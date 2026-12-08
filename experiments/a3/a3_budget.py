#!/usr/bin/env python3
"""A3 定稿：复用 KD-tree 的 ICP（workers=-1），扫 src 密度，给"单次配准"的真实成本-精度曲线。

已确认的坑：
  * Open3D registration_icp 每次重建目标 KD-tree（3.35M -> ~850ms/次），不可用于在线。
  * 实测 query workers=-1 比单线程快 8x（full tree 52 -> 6.4ms）。
  * 之前"降点数掉精度"是因为 src[::k] 按环序抽样产生空间混叠；正确用体素降采样。

输出：src 密度 vs (耗时, 基线精度, 大偏移恢复率)。这是 BCR 在线实现的算力预算表。
"""
import numpy as np, os, time, rosbag, json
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

def icp(src, tree, mp, mn, T0, max_dist=0.5, iters=25, tol=1e-4):
    R,t=T0[:3,:3].copy(),T0[:3,3].copy()
    for _ in range(iters):
        p=(R@src.T).T+t
        d,idx=tree.query(p,workers=-1)
        mask=d<max_dist
        if mask.sum()<30: break
        q,n,pp=mp[idx[mask]],mn[idx[mask]],p[mask]
        J=np.zeros((len(pp),6)); J[:,:3]=np.cross(pp,n); J[:,3:]=n
        b=np.einsum("ij,ij->i",n,(q-pp))
        xa,*_=np.linalg.lstsq(J,b,rcond=1e-6)
        R=rodrigues(xa[:3])@R; t=t+xa[3:]
        if np.linalg.norm(xa)<tol: break
    return np.vstack([np.hstack([R,t.reshape(3,1)]),[0,0,0,1]])

def vox_idx(P,v):
    key=np.floor(P/v).astype(np.int64); _,ui=np.unique(key,axis=0,return_index=True); return ui

# 地图：0.1 体素 + 预建树（只建一次，在线复用）
ui=vox_idx(mpts,0.1); mp,mn=mpts[ui],mnrm[ui]
t0=time.perf_counter(); tree=cKDTree(mp); tb=(time.perf_counter()-t0)*1000
print(f"map vox0.1={len(mp)}  tree build={tb:.0f}ms (离线一次)", flush=True)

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
    if i in (100,200,300,400,500,600):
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

# ===== src 密度扫描 =====
print("\n"+"="*80)
print("### src 体素密度 vs 成本/精度/恢复率（map vox0.1, iters<=25, workers=-1）")
print("="*80)
print(f"{'srcvox':>7s} {'npts':>5s} {'time_ms':>8s} {'base_err':>9s} | " +
      " ".join(f"rec{o:.1f}" for o in (0.5,1.0,1.5)))
results=[]
for svox in (0.04,0.06,0.10,0.15,0.20):
    times=[]; berrs=[]; recs={0.5:[],1.0:[],1.5:[]}; npts=[]
    for tk,xyz in frames:
        Tk=pose_at(tk); src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T
        src=src[vox_idx(src,svox)]
        if len(src)<150: continue
        npts.append(len(src))
        vv=vel_at(tk); h=vv[:2]/np.linalg.norm(vv[:2]); h3=np.array([h[0],h[1],0.0])
        # 基线计时（3 次取中位）
        tt=[]
        for _ in range(3):
            t0=time.perf_counter(); Tb=icp(src,tree,mp,mn,Tk.copy()); tt.append((time.perf_counter()-t0)*1000)
        times.append(np.median(tt)); berrs.append(np.linalg.norm((Tb@np.linalg.inv(Tk))[:3,3]))
        for off in (0.5,1.0,1.5):
            T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
            To=icp(src,tree,mp,mn,T0); e=np.linalg.norm((To@np.linalg.inv(Tk))[:3,3])
            recs[off].append(e<0.15)
    if not times: continue
    row=dict(srcvox=svox, npts=int(np.median(npts)), time_ms=float(np.median(times)),
             base_err_med=float(np.median(berrs)), base_err_p90=float(np.percentile(berrs,90)),
             rec={o:float(np.mean(v)) for o,v in recs.items()})
    results.append(row)
    print(f"{svox:7.2f} {row['npts']:5d} {row['time_ms']:8.2f} {row['base_err_med']:9.4f} | " +
          " ".join(f"{row['rec'][o]*100:4.0f}%" for o in (0.5,1.0,1.5)))

print("\n### 基线误差分布（srcvox=0.06, 逐帧）")
tk,xyz=frames[2]; Tk=pose_at(tk); src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T; src=src[vox_idx(src,0.06)]
tt=[]
for _ in range(10):
    t0=time.perf_counter(); Tb=icp(src,tree,mp,mn,Tk.copy()); tt.append((time.perf_counter()-t0)*1000)
print(f"  npts={len(src)} time med={np.median(tt):.2f} min={min(tt):.2f} max={max(tt):.2f}")

json.dump(dict(map_pts=len(mp), tree_build_ms=tb, results=results),
          open("experiments/a3/a3_budget.json","w"), indent=1)
print("\n-> experiments/a3/a3_budget.json")
