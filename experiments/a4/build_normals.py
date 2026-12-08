#!/usr/bin/env python3
"""从地图 PCD 读点云 + 自算 PCA 法向，存 npz 缓存。
地图 PCD 的 normal 字段全为 0，必须自算（k=12）。
用法: build_normals.py MAP_PCD OUT_NPZ [K] [VOXEL]
"""
import numpy as np, sys
from scipy.spatial import cKDTree

PCD = sys.argv[1]; OUT = sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 12
VOXEL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0

def read_pcd(path):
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
        return np.stack([buf['x'],buf['y'],buf['z']],1).astype(np.float64)

P = read_pcd(PCD)
P = P[np.isfinite(P).all(1)]
print(f"raw {len(P)}", flush=True)

if VOXEL > 0:
    key = np.floor(P/VOXEL).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    P = P[idx]
    print(f"voxel {VOXEL} -> {len(P)}", flush=True)

tree = cKDTree(P)
_, nb = tree.query(P, k=K+1)
N = np.zeros_like(P)
for i in range(0, len(P), 50000):
    blk = nb[i:i+50000]
    Q = P[blk]; Q = Q - Q.mean(1, keepdims=True)
    C = np.einsum("mki,mkj->mij", Q, Q)/float(K+1)
    w, v = np.linalg.eigh(C)
    N[i:i+50000] = v[:, :, 0]
    if (i//50000) % 10 == 0: print(f"  normals {i+len(blk)}/{len(P)}", flush=True)

np.savez(OUT, pts=P, nrm=N)
print(f"saved {OUT} n={len(P)}")
