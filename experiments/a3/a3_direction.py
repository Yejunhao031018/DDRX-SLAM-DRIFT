#!/usr/bin/env python3
"""关键检验：ICP 从大偏移失败时，误差是【沿航向】还是【各向都有】？

如果误差几乎全在航向 -> 沿航向不可辨（arXiv:2607.03699 的结论在配准层面重演），
  则"不确定性加权单次配准"只能救横向，救不了航向 -> 方法必须靠别的观测补航向。
如果误差各向都有 -> 是收敛域问题，加权/放宽门限有意义。

用 a3 的同一配置，记录 To 相对 Tk 的误差向量，投影到 (航向 h, 横向 l, 竖 z)。
"""
import numpy as np, os, time, rosbag
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR="map/loc_robust_1123_222906"; CACHE="experiments/a4/map_normals_robust.npz"; BAG="loc_robust.bag"
z=np.load(CACHE); mpts,mnrm=z["pts"],z["nrm"]
ui=np.floor(mpts/0.2).astype(np.int64); _,u=np.unique(ui,axis=0,return_index=True)
mp,mn=mpts[u],mnrm[u]; tree=cKDTree(mp)
print(f"map vox0.2={len(mp)}")

def rodrigues(w):
    th=np.linalg.norm(w)
    if th<1e-12: return np.eye(3)
    k=w/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp(src,T0,max_dist=0.5,iters=30):
    R,t=T0[:3,:3].copy(),T0[:3,3].copy()
    for _ in range(iters):
        p=(R@src.T).T+t; d,idx=tree.query(p,workers=-1)
        mask=d<max_dist
        if mask.sum()<30: break
        q,n,pp=mp[idx[mask]],mn[idx[mask]],p[mask]
        J=np.zeros((len(pp),6)); J[:,:3]=np.cross(pp,n); J[:,3:]=n
        b=np.einsum("ij,ij->i",n,(q-pp))
        xa,*_=np.linalg.lstsq(J,b,rcond=1e-6)
        R=rodrigues(xa[:3])@R; t=t+xa[3:]
        if np.linalg.norm(xa)<1e-4: break
    return np.vstack([np.hstack([R,t.reshape(3,1)]),[0,0,0,1]])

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
    if i in (60,120,180,240,300,360,420,480):
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        raw=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
        xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()

print("\n"+"="*86)
print("### 失败时的误差方向分解（沿航向 off=1.0m 注入，看 ICP 恢复后残差在哪）")
print("="*86)
print(f"{'frame':>6s} {'v':>5s} {'err':>6s} | {'along':>7s} {'lat':>7s} {'z':>7s} | {'|along|/|err|':>13s}")
al_frac=[]
for tk,xyz in frames:
    Tk=pose_at(tk); src=(Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T
    if len(src)>2600: src=src[::max(1,len(src)//2600)]
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2]); h=vv[:2]/sp
    h3=np.array([h[0],h[1],0.0]); l3=np.array([-h[1],h[0],0.0])
    T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*1.0
    To=icp(src.copy(),T0)
    de=(To@np.linalg.inv(Tk))[:3,3]
    ea=de@h3; el=de@l3; ez=de[2]; en=np.linalg.norm(de)
    if en>0.05: al_frac.append(abs(ea)/en)
    print(f"{tk:6.0f} {sp:5.1f} {en:6.3f} | {ea:+7.3f} {el:+7.3f} {ez:+7.3f} | {abs(ea)/max(en,1e-9):13.2f}")
if al_frac:
    print(f"\n  失败帧中 |沿航向|/总误差 中位 = {np.median(al_frac):.2f}  (1.0=误差全在航向)")
