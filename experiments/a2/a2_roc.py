#!/usr/bin/env python3
"""A2：配准验收判据 ROC —— 在线可得的信号里，哪个能判"这次配错了"？

背景：方法把越界成功率从 0-3% 提到 79-88%，但残余 12-17% 的失败是
"confidently wrong"：算出来一个位姿、inlier 还不低、但其实是另一个地方。
这正是最初 BCR 的"盆地验收"要解决的问题。这里把它做成可量化的 ROC。

在线可得的候选信号（都不需要真值）：
  s1   : 距离场搜索的最优峰值 score_best
  s2   : 峰值占满分比例 score_best / (M)  （M=参与打分点数，score<=M）
  s3   : 峰值锐度 score_best / score_second_mode （次峰在空间上隔开 >1m）
  s4   : 相对提升 score_best / score_at_T0  （比原初值好多少）
  s5   : 精配 inlier 比例
  s6   : 精配 rms
  s7   : 精配后的距离场分数（与 s1 不同：这是收敛后的）
  s8   : 组合：s3 与 s5 的秩和

标签：correct := (e - base) <= 0.10 m  （相对判据，与前面一致）
      同时报告绝对判据 e<0.15 的结果

设计：15 帧 x 12 个随机偏移(0-3m, yaw ±8°) = 180 次配准，
保证成功/失败都有足够样本，AUC 才有统计意义。
"""
import numpy as np, os, sys, time, rosbag, json
sys.path.insert(0,"src/lidar_localization/scripts")
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from sklearn.metrics import roc_auc_score, roc_curve
import map_localizer as ML

sys.path.insert(0, "experiments/report")
try:
    from progress import Reporter
except Exception:                                    # 进度上报是可选装饰
    class Reporter:
        def __init__(self, *a, **k): pass
        def update(self, *a, **k): pass
        def log(self, *a, **k): pass
        def done(self, *a, **k): pass
        def fail(self, *a, **k): pass

rng = np.random.default_rng(20261208)

MAP_DIR="map/loc_robust_1123_222906"; BAG="loc_robust.bag"
raw=ML.read_pcd_xyz(os.path.join(MAP_DIR,"all_downsampled_points.pcd"))
mp50=ML.voxel_downsample(raw,0.50); tree50=cKDTree(mp50)
mp25=ML.voxel_downsample(raw,0.25); mn25,_=ML.estimate_features(mp25,k=10); tree25=cKDTree(mp25)
print(f"map: vox0.50={len(mp50)} vox0.25={len(mp25)}", flush=True)

r=np.loadtxt(os.path.join(MAP_DIR,"lidar_poses.txt"))
ts_,tvec,qq=r[:,0],r[:,1:4],r[:,4:8]; tr=ts_-ts_[0]
cs_t=[CubicSpline(tr,tvec[:,i]) for i in range(3)]
rv=Rot.from_quat(qq).as_rotvec(); cs_r=[CubicSpline(tr,rv[:,i]) for i in range(3)]
def pose_at(tk):
    T=np.eye(4); T[:3,:3]=Rot.from_rotvec([c(tk) for c in cs_r]).as_matrix(); T[:3,3]=[c(tk) for c in cs_t]; return T
def vel_at(tk,e=0.01):
    tk=np.clip(tk,e,tr[-1]-e); return (np.array([c(tk+e) for c in cs_t])-np.array([c(tk-e) for c in cs_t]))/(2*e)

NSCORE=200
def search_detail(tree, src, T0, rngm, step, yaw_rng, yaw_step, sigma=0.5):
    """返回 (best_off, best_score, second_mode_score, score_at_T0, M)

    绕【位姿自身】旋转（见 map_localizer._corr_search）；sigma 与步长耦合
    sigma_eff=max(sigma, 1.5*step)，否则真解落在格点间会被判零分。
    """
    s=src[::max(1,len(src)//NSCORE)][:NSCORE]; M=len(s)
    sigma=max(sigma, 1.5*step)
    p0=(T0[:3,:3]@s.T).T                      # 只旋转到世界方向，不平移
    t0=T0[:3,3]
    xs=np.arange(-rngm,rngm+1e-9,step); yaws=np.arange(-yaw_rng,yaw_rng+1e-9,yaw_step)
    cands=[(dx,dy,dyaw) for dx in xs for dy in xs for dyaw in yaws]; C=len(cands)
    cs=np.cos(np.radians([c[2] for c in cands])); sn=np.sin(np.radians([c[2] for c in cands]))
    dxs=np.array([c[0] for c in cands]); dys=np.array([c[1] for c in cands])
    x0=np.tile(p0[:,0],C); y0=np.tile(p0[:,1],C); z0=np.tile(p0[:,2],C)
    cx=np.repeat(cs,M); sx=np.repeat(sn,M); ddx=np.repeat(dxs,M); ddy=np.repeat(dys,M)
    P=np.empty((C*M,3))
    P[:,0]=x0*cx-y0*sx+t0[0]+ddx; P[:,1]=x0*sx+y0*cx+t0[1]+ddy; P[:,2]=z0+t0[2]
    d,_=tree.query(P,workers=-1)
    sc=np.exp(-(d*d)/(sigma*sigma)).reshape(C,M).sum(1)
    b=int(np.argmax(sc))
    best=(dxs[b],dys[b],cands[b][2])
    # 次峰：与最优在 x/y 上隔开 >1.0m 或 yaw 隔开 >6° 的最优候选
    far=(np.abs(dxs-dxs[b])>1.0)|(np.abs(dys-dys[b])>1.0)|(np.abs(np.array([c[2] for c in cands])-best[2])>6.0)
    s2=float(sc[far].max()) if far.any() else 0.0
    # T0 自身的分数（dx=dy=dyaw=0 是否在网格里）
    m0=(np.abs(dxs)<1e-9)&(np.abs(dys)<1e-9)&(np.abs(np.array([c[2] for c in cands]))<1e-9)
    s0=float(sc[m0][0]) if m0.any() else float("nan")
    return best, float(sc[b]), s2, s0, M

def apply_cand(T0, dx, dy, dyaw):
    """绕位姿自身旋转 + 世界系平移。"""
    T=T0.copy(); T[:3,:3]=ML.rot_z(dyaw)@T0[:3,:3]
    T[:3,3]=T0[:3,3]+np.array([dx,dy,0.0]); return T

def pipeline_full(src, T0, tree_s, mp_f, mn_f, tree_f):
    """完整方法，返回位姿 + 全部在线信号"""
    t0=time.perf_counter()
    (dx,dy,dyaw),sb,s2,s0,M = search_detail(tree_s,src,T0,3.0,1.0,6.0,3.0)
    Tb=apply_cand(T0,dx,dy,dyaw)
    (dx2,dy2,dyaw2),sb2,s2b2,_,_ = search_detail(tree_s,src,Tb,1.0,0.25,3.0,1.5)
    Ts=apply_cand(Tb,dx2,dy2,dyaw2)
    t_search=(time.perf_counter()-t0)*1000
    t0=time.perf_counter()
    Tf,inl,rms=ML.point_to_plane(src,mp_f,mn_f,tree_f,Ts,max_dist=0.4,iters=30)
    t_fine=(time.perf_counter()-t0)*1000
    # 收敛后的距离场分数
    s_ = src[::max(1,len(src)//NSCORE)][:NSCORE]
    d,_=tree_s.query(ML.transform_pts(Tf,s_),workers=-1)
    s_fin=float(np.exp(-(d*d)/0.25).sum())
    return dict(T=Tf,t_search=t_search,t_fine=t_fine,
                s_best=sb,s_frac=sb/M,s_sharp=sb/max(s2,1e-9),s_ratio=sb/max(s0,1e-9),
                inlier=float(inl),rms=float(rms),s_fin=s_fin,M=M)

bg=rosbag.Bag(BAG); frames=[]; i=0
for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
    if i%20==0 and i>=40:
        n,ps=m.width*m.height,m.point_step
        dt=np.dtype({"names":[f.name for f in m.fields],"formats":["<f4"]*len(m.fields),
                     "offsets":[f.offset for f in m.fields],"itemsize":ps})
        rb=np.frombuffer(m.data,dtype=dt,count=n)
        xyz=np.stack([rb["x"],rb["y"],rb["z"]],1).astype(np.float64); xyz=xyz[np.isfinite(xyz).all(1)]
        frames.append((m.header.stamp.to_sec()-ts_[0],xyz))
    i+=1
bg.close()
print(f"候选帧={len(frames)}", flush=True)

rows=[]
print("\n逐帧 x 12 随机偏移 ...", flush=True)
REP=Reporter("A2 重跑：验收判据 ROC", total=len(frames))
REP.log(f"候选帧 {len(frames)}，每帧 12 个随机偏移")
for tki,(tk,xyz) in enumerate(frames):
    Tk=pose_at(tk)
    src=ML.voxel_downsample((Tk[:3,:3].T@(xyz-Tk[:3,3]).T).T,0.10)
    vv=vel_at(tk); sp=np.linalg.norm(vv[:2])
    if len(src)<150:
        REP.update(tki+1, note=f"跳过 tk={tk:.0f}（点数不足）")
        continue
    Tb0,_,_=ML.point_to_plane(src,mp25,mn25,tree25,Tk.copy(),max_dist=0.4,iters=30)
    base=float(np.linalg.norm((Tb0@np.linalg.inv(Tk))[:3,3]))
    if base>0.12:
        REP.update(tki+1, note=f"跳过 tk={tk:.0f}（base={base:.2f}）")
        REP.log(f"跳帧 tk={tk:.0f} base={base:.2f}>0.12")
        continue        # 论文口径：只评估本来就能配上的帧
    for k in range(12):
        mag=rng.uniform(0.2,3.0); ang=rng.uniform(0,2*np.pi)
        dyaw=rng.uniform(-8,8)
        T0=Tk.copy()
        T0[:3,3]=T0[:3,3]+np.array([np.cos(ang),np.sin(ang),0.0])*mag
        Rz=np.eye(3); a=np.radians(dyaw); Rz[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
        T0[:3,:3]=Rz@T0[:3,:3]
        o=pipeline_full(src,T0,tree50,mp25,mn25,tree25)
        e=float(np.linalg.norm((o["T"]@np.linalg.inv(Tk))[:3,3]))
        rows.append(dict(tk=float(tk),sp=float(sp),base=base,mag=float(mag),dyaw=float(dyaw),
                         e=e,ok_rel=bool(e-base<=0.10),ok_abs=bool(e<0.15),
                         **{k2:v for k2,v in o.items() if k2!="T"}))
    print(f"  {tki+1}/{len(frames)} n={len(rows)}", flush=True)
    okn=sum(1 for r in rows if r["ok_rel"])
    REP.update(tki+1, note=f"帧 {len(rows)//12} · 样本 {len(rows)} · 成功 {okn}/{len(rows)} ({okn/len(rows)*100:.0f}%)")
    REP.log(f"tk={tk:.0f} n={len(rows)} 成功率 {okn/len(rows)*100:.0f}%")
REP.log(f"采集完成：{len(rows)} 个样本，开始算 ROC")

print(f"\n总样本={len(rows)}  相对判据成功={np.mean([r['ok_rel'] for r in rows])*100:.0f}%  "
      f"绝对判据成功={np.mean([r['ok_abs'] for r in rows])*100:.0f}%")

FEATS=[("s_best","距离场峰值"),("s_frac","峰值占满分比"),("s_sharp","峰值锐度(s1/s2)"),
       ("s_ratio","相对原初值提升"),("inlier","精配 inlier"),("rms","精配 rms"),
       ("s_fin","收敛后距离场分")]
for label_name, label in [("相对 e-base<=0.10", "ok_rel"), ("绝对 e<0.15", "ok_abs")]:
    y=np.array([r[label] for r in rows])
    print(f"\n{'='*74}\n### ROC（标签={label_name}，正=成功 n={y.sum()}/{len(y)}）\n{'='*74}")
    print(f"{'信号':>18s} {'AUC':>7s} {'方向':>6s}  {'最优阈值':>10s} {'TPR':>6s} {'FPR':>6s}")
    best=[]
    for key,nm in FEATS:
        x=np.array([r[key] for r in rows], float)
        x=np.nan_to_num(x, nan=np.nanmedian(x))
        auc=roc_auc_score(y,x)
        sign=+1 if auc>=0.5 else -1
        auc_c=max(auc,1-auc)
        xx=x if sign>0 else -x
        fpr,tpr,thr=roc_curve(y,xx)
        # 选 TPR>=0.95 的最小 FPR
        idx=np.where(tpr>=0.95)[0]
        j=idx[0] if len(idx) else len(tpr)-1
        th=thr[j]*(1 if sign>0 else 1)
        print(f"{nm:>18s} {auc_c:7.3f} {'越高越好' if sign>0 else '越低越好'}  "
              f"{('%.3f'%th):>10s} {tpr[j]:6.3f} {fpr[j]:6.3f}")
        best.append((auc_c,nm,sign,th))
    best.sort(reverse=True)
    print(f"  -> 最强单信号: {best[0][1]} (AUC={best[0][0]:.3f})")

json.dump(rows, open("experiments/a2/a2_roc.json","w"), indent=1)
REP.done(f"{len(rows)} 个样本 · 成功率 {np.mean([r['ok_rel'] for r in rows])*100:.0f}%")
print("\n-> experiments/a2/a2_roc.json")
