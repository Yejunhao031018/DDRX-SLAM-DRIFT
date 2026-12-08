#!/usr/bin/env python3
"""A4 可行性：哪些会话自己会重复经过同一地点（自 revisit）？
同一会话内 revisit = 同一地点、不同时刻、同一次建图。
这是 A4 的【最弱可行版本】：若无跨会话重叠，至少能测会话内时间稳定性。
"""
import numpy as np, rosbag

BASE = "/home/yjh/fast_livo2_ws/"
BAGS = ["loc_layer.bag","loc_layer.bag2.bag","loc_layer.bag5.bag","loc_robust.bag"]

def traj(b):
    bg=rosbag.Bag(BASE+b); P=[];T=[]
    for _,m,_ in bg.read_messages(topics=["/aft_mapped_to_init"]):
        pp=m.pose.pose.position; P.append([pp.x,pp.y]); T.append(m.header.stamp.to_sec())
    bg.close(); return np.array(P),np.array(T)

from scipy.spatial import cKDTree
def revisit_stats(P,T,gap=15.0,dmax=1.0,k=25):
    tr=cKDTree(P)
    dd,ii=tr.query(P,k=min(k,len(P)))
    best=np.full(len(P),np.inf); bestt=np.zeros(len(P))
    for j in range(1,dd.shape[1]):
        ok=np.abs(T[ii[:,j]]-T)>gap
        upd=ok & (dd[:,j]<best)
        best[upd]=dd[upd,j]; bestt[upd]=T[ii[upd,j]]
    hit=best<dmax
    # 连续段：多少个不同帧有 revisit
    return hit.sum(), len(P), best, bestt

print("=== 各 bag 自 revisit（同会话内，>=15s 后再到同地点）===")
for b in BAGS:
    P,T=traj(b)
    n,N,best,bt=revisit_stats(P,T)
    print(f"\n{b:22s} n={N}")
    for dm in (0.5,1.0,2.0):
        h,_,_,_=revisit_stats(P,T,dmax=dm)
        print(f"   <{dm}m 的帧: {h:4d} ({h/N*100:4.0f}%)")
    if n>0:
        print(f"   最佳配对距离中位={np.median(best[best<1.0]):.2f}m  时间间隔中位={np.median(np.abs(bt[best<1.0]-T[best<1.0])):.0f}s")

print("\n=== 地图自身轨迹的自 revisit（M214058 / M221042 / Mrobust）===")
for d in ["loc_1123_214058","loc_1123_221042","loc_robust_1123_222906"]:
    A=np.loadtxt(BASE+f"map/{d}/lidar_poses.txt")
    P=A[:,1:3]; T=A[:,0]
    n,N,best,bt=revisit_stats(P,T)
    print(f"\n{d:26s} n={N}")
    for dm in (0.5,1.0,2.0):
        h,_,_,_=revisit_stats(P,T,dmax=dm)
        print(f"   <{dm}m 的帧: {h:4d} ({h/N*100:4.0f}%)")
