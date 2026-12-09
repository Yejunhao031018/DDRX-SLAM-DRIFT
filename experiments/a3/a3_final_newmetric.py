#!/usr/bin/env python3
"""A1+A3 最终验证：延迟位移的解法「batched 距离场搜索 + 单次精配」。

这是论文方法的实验章核心：
  * 基线（现有管线）：单次 ICP 从延迟位移出发 -> 大位移失败
  * 本方法：批量距离场搜索选种子 -> 单次精配 -> 大位移也能收敛

设计（严谨性）：
  - 20 帧，覆盖全轨迹（每 30 帧取一帧）
  - 判据用【相对判据】：fail := e - base > 0.10 m（base 为该帧 0 偏移误差）
    绝对 0.15m 会误伤基线本身就有 0.1m 的帧
  - 对照：纯 ICP 从同样偏移出发
  - 报告耗时分解

输出 JSON 供绘图。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:                                    # 进度上报是可选装饰，不能影响实验
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass
        def fail(self, *a, **k): pass

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
raw=ML.read_pcd_xyz(os.path.join(MAP_DIR,"all_downsampled_points.pcd"))
mp50=ML.voxel_downsample(raw,0.50); tree50=cKDTree(mp50)
mp25=ML.voxel_downsample(raw,0.25); mn25,_=ML.estimate_features(mp25,k=10); tree25=cKDTree(mp25)
print(f"map: vox0.50={len(mp50)} (搜索)  vox0.25={len(mp25)} (精配)", flush=True)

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
    if i%30==0 and i>=30:
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        rb=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([rb["x"],rb["y"],rb["z"]],1).astype(np.float64); xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()
print(f"frames={len(frames)}", flush=True)
REP=Reporter("A3 v2 本体系度量", total=len(frames))
REP.log(f"帧数 {len(frames)}，地图 vox0.50={len(mp50)} / vox0.25={len(mp25)}")

def search_batched(tree, src, T0, rng, step, yaw_rng, yaw_step, sigma=0.5, nscore=200):
    """绕【位姿自身】旋转的批量距离场搜索（见 map_localizer._corr_search 的说明）。

    候选: p' = Rz(dyaw)·R0·s + t0 + (dx,dy,0)
    不是 p' = Rz(dyaw)·(R0·s + t0) + (dx,dy,0)（绕世界原点，有杠杆项 |t0|·δyaw）。
    sigma 与步长耦合: sigma_eff = max(sigma, 1.5*step)，否则真解落在格点间会被判零分。
    """
    s=src[::max(1,len(src)//nscore)][:nscore]; M=len(s)
    sigma=max(sigma, 1.5*step)
    p0=(T0[:3,:3]@s.T).T                     # 只旋转到世界方向，不平移
    t0=T0[:3,3]
    xs=np.arange(-rng,rng+1e-9,step); yaws=np.arange(-yaw_rng,yaw_rng+1e-9,yaw_step)
    cands=[(dx,dy,dyaw) for dx in xs for dy in xs for dyaw in yaws]; C=len(cands)
    cs=np.cos(np.radians([c[2] for c in cands])); sn=np.sin(np.radians([c[2] for c in cands]))
    dxs=np.array([c[0] for c in cands]); dys=np.array([c[1] for c in cands])
    x0=np.tile(p0[:,0],C); y0=np.tile(p0[:,1],C); z0=np.tile(p0[:,2],C)
    cx=np.repeat(cs,M); sx=np.repeat(sn,M); ddx=np.repeat(dxs,M); ddy=np.repeat(dys,M)
    P=np.empty((C*M,3))
    P[:,0]=x0*cx-y0*sx+t0[0]+ddx; P[:,1]=x0*sx+y0*cx+t0[1]+ddy; P[:,2]=z0+t0[2]
    d,_=tree.query(P,workers=-1)
    sc=np.exp(-(d*d)/(sigma*sigma)).reshape(C,M).sum(1)
    return cands[int(np.argmax(sc))]

def apply_cand(T0, dx, dy, dyaw):
    """绕位姿自身旋转 + 世界系平移。"""
    T=T0.copy(); T[:3,:3]=ML.rot_z(dyaw)@T0[:3,:3]
    T[:3,3]=T0[:3,3]+np.array([dx,dy,0.0]); return T

def pipeline(src, T0, tree_search, mp_f, mn_f, tree_f, rng=3.0):
    t0=time.perf_counter()
    dx,dy,dyaw=search_batched(tree_search,src,T0,rng,1.0,6.0,3.0)
    Tb=apply_cand(T0,dx,dy,dyaw)
    # 细搜
    dx,dy,dyaw=search_batched(tree_search,src,Tb,1.0,0.25,3.0,1.5)
    Ts=apply_cand(Tb,dx,dy,dyaw)
    t_search=(time.perf_counter()-t0)*1000
    t0=time.perf_counter()
    Tf,inl,rms=ML.point_to_plane(src,mp_f,mn_f,tree_f,Ts,max_dist=0.4,iters=30)
    t_fine=(time.perf_counter()-t0)*1000
    return Tf,t_search,t_fine

OFFS=[0.0,0.5,1.0,1.5,2.0,2.5,3.0]
res=[]
print("\n逐帧（判据: fail if e-base>0.10）", flush=True)
REP.total=len(frames)
nskip=0
for tki,(tk,xyz) in enumerate(frames):
    Tk=pose_at(tk)
    src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.10)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
    if len(src)<150 or sp<0.5:
        nskip+=1
        REP.update(tki+1, note=f"跳过 tk={tk:.0f}（点数/速度不足）")
        continue
    h=vv[:2]/sp; h3=np.array([h[0],h[1],0.0])
    # base
    Tb0,_,_=ML.point_to_plane(src,mp25,mn25,tree25,Tk.copy(),max_dist=0.4,iters=30)
    base=np.linalg.norm((np.linalg.inv(Tb0)@Tk)[:3,3])
    rec={"tk":float(tk),"sp":float(sp),"base":float(base),"n":int(len(src))}
    for off in OFFS:
        T0=Tk.copy(); T0[:3,3]=T0[:3,3]+h3*off
        # 纯 ICP
        Tp,_,_=ML.point_to_plane(src,mp25,mn25,tree25,T0.copy(),max_dist=0.4,iters=30)
        ep=np.linalg.norm((np.linalg.inv(Tp)@Tk)[:3,3])
        # 本方法
        Tf,t_s,t_f=pipeline(src,T0,tree50,mp25,mn25,tree25)
        ef=np.linalg.norm((np.linalg.inv(Tf)@Tk)[:3,3])
        rec[f"off{off}"]=dict(pure=float(ep),ours=float(ef),t_s=float(t_s),t_f=float(t_f))
    res.append(rec)
    print(f"  {tki+1}/{len(frames)} tk={tk:.0f} v={sp:.1f} base={base:.3f}", flush=True)
    cur=rec[f"off{off}"]
    REP.update(tki+1, note=f"帧 {len(res)} · tk={tk:.0f} · v={sp:.1f} m/s · base={base:.3f} m")
    REP.log(f"tk={tk:.0f} v={sp:.1f} base={base:.3f} | 3.0m: ICP {rec['off3.0']['pure']:.2f} 本方法 {rec['off3.0']['ours']:.2f}")
REP.log(f"完成：{len(res)} 帧可用，{nskip} 帧跳过")

print("\n"+"="*90)
print("### 汇总（相对判据：e-base>0.10m 记失败；n=%d 帧）"%len(res))
print("="*90)
print(f"{'offset':>6s} | {'纯ICP失败率':>11s} {'err med':>8s} | {'本方法失败率':>11s} {'err med':>8s} | {'search_ms':>9s} {'fine_ms':>8s}")
summary={}
for off in OFFS:
    pf=[r[f"off{off}"]["pure"]-r["base"]>0.10 for r in res]
    of=[r[f"off{off}"]["ours"]-r["base"]>0.10 for r in res]
    pe=[r[f"off{off}"]["pure"] for r in res]; oe=[r[f"off{off}"]["ours"] for r in res]
    ts_=np.median([r[f"off{off}"]["t_s"] for r in res]); tf_=np.median([r[f"off{off}"]["t_f"] for r in res])
    summary[str(off)]=dict(pure_fail=float(np.mean(pf)),ours_fail=float(np.mean(of)),
                           pure_err_med=float(np.median(pe)),ours_err_med=float(np.median(oe)),
                           t_search=float(ts_),t_fine=float(tf_))
    print(f"{off:6.1f} | {np.mean(pf)*100:10.0f}% {np.median(pe):8.3f} | "
          f"{np.mean(of)*100:10.0f}% {np.median(oe):8.3f} | {ts_:9.1f} {tf_:8.1f}")

json.dump(dict(rows=res,summary=summary,n=len(res)),
          open("experiments/a3/a3_final_newmetric.json","w"),indent=1)
print("\n-> experiments/a3/a3_final_newmetric.json")
REP.done(f"{len(res)} 帧 × {len(OFFS)} 偏移完成")
