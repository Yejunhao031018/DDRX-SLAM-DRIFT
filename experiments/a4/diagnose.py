#!/usr/bin/env python3
"""A4 前提诊断：
  1) 每个 bag 的单帧点云对每张地图的 frame-level NN（判断是否同系）
  2) bag 两两轨迹在【同一坐标系】下的重叠度

关键：单帧点云 NN 小 = 该 bag 的 world 系与地图系一致。
     （只看轨迹点到地图点的距离会被地图覆盖范围骗。）
"""
import numpy as np, rosbag, itertools, json

BAGS = ["loc_layer.bag","loc_layer.bag2.bag","loc_layer.bag3.bag",
        "loc_layer.bag4.bag","loc_layer.bag5.bag","loc_robust.bag"]
MAPS = {"M214058":"map/loc_1123_214058/all_downsampled_points.pcd",
        "M221042":"map/loc_1123_221042/all_downsampled_points.pcd",
        "Mrobust":"map/loc_robust_1123_222906/all_downsampled_points.pcd",
        "M1119":  "map/map_1119_yjh_v4/all_downsampled_points.pcd"}
BASE = "/home/yjh/fast_livo2_ws/"

def read_pcd(path, step):
    with open(path,'rb') as f:
        hdr={}
        while True:
            line=f.readline().decode('ascii','ignore').strip()
            if not line: continue
            p=line.split()
            if p[0]=='DATA': hdr['DATA']=p[1]; break
            hdr[p[0]]=p[1:]
        n=int(hdr['POINTS'][0])
        dt=np.dtype([(fl,'<f4') for fl in hdr['FIELDS']])
        buf=np.frombuffer(f.read(n*dt.itemsize),dtype=dt,count=n)
        P=np.stack([buf['x'],buf['y'],buf['z']],1).astype(np.float64)
    P=P[np.isfinite(P).all(1)]
    return P[::step]

def get_clouds(bagpath, k=5):
    bg=rosbag.Bag(bagpath)
    total=bg.get_message_count("/cloud_registered")
    step=max(1, total//k)
    out=[]; i=0
    for _,m,_ in bg.read_messages(topics=["/cloud_registered"]):
        if i % step == 0:
            n,ps=m.width*m.height,m.point_step
            dt=np.dtype({"names":[f.name for f in m.fields],
                         "formats":["<f4"]*len(m.fields),
                         "offsets":[f.offset for f in m.fields],"itemsize":ps})
            raw=np.frombuffer(m.data,dtype=dt,count=n)
            C=np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
            C=C[np.isfinite(C).all(1)]
            if len(C)>200: out.append(C[::5])
        i+=1
    bg.close(); return out

def get_traj(bagpath):
    bg=rosbag.Bag(bagpath); P=[];T=[]
    for _,m,_ in bg.read_messages(topics=["/aft_mapped_to_init"]):
        pp=m.pose.pose.position; P.append([pp.x,pp.y]); T.append(m.header.stamp.to_sec())
    bg.close(); return np.array(P),np.array(T)

from scipy.spatial import cKDTree
print("building map trees...", flush=True)
trees={k:cKDTree(read_pcd(BASE+v, 8)) for k,v in MAPS.items()}
for k,t in trees.items(): print(f"  {k}: {t.n}", flush=True)

print(f"\n=== 1) 单帧点云 frame-level NN（中位 m / 5 帧中 <0.3m 的比例）===")
print(f"{'bag':22s}"+"".join(f"{k:>16s}" for k in MAPS))
frame_ok={}
for b in BAGS:
    cs=get_clouds(BASE+b)
    row=[]; ok={}
    for k,t in trees.items():
        meds=[np.median(t.query(c)[0]) for c in cs]
        frac=np.mean(np.array(meds)<0.3)
        ok[k]=frac
        row.append(f"{np.median(meds):6.2f}/{frac*100:4.0f}%")
    frame_ok[b]=ok
    print(f"{b:22s}"+"".join(f"{r:>16s}" for r in row))

print(f"\n=== 2) bag 轨迹两两重叠（同系前提下；A 的位姿有多少落在 B 的 1.0m 内）===")
trajs={b:get_traj(BASE+b) for b in BAGS}
print(f"{'':22s}"+"".join(f"{b.replace('loc_','').replace('.bag',''):>11s}" for b in BAGS))
for a in BAGS:
    Pa=trajs[a][0]; row=[]
    for b in BAGS:
        Pb=trajs[b][0]
        dd,_=cKDTree(Pb).query(Pa)
        row.append(f"{(dd<1.0).mean()*100:10.0f}%")
    print(f"{a:22s}"+"".join(row))

json.dump({"frame_ok":frame_ok}, open("experiments/a4/diag.json","w"), indent=1)
