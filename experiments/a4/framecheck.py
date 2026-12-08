#!/usr/bin/env python3
"""检查某个 bag 的单帧点云，在其自身 odom 位姿下，能否直接对上一张先验地图。

base=0.000 的病根：ICP 第一次迭代就 <30 个对应点 -> 直接 break，
T_best == T_init -> 误差恒 0。说明坐标系没对齐，不是没盆地。
"""
import numpy as np, rosbag, sys

MAP_PCD = sys.argv[1]
BAG = sys.argv[2]
DN = int(sys.argv[3]) if len(sys.argv) > 3 else 10   # 取第 DN 帧

def read_pcd(path):
    with open(path, 'rb') as f:
        hdr = {}
        while True:
            line = f.readline().decode('ascii', 'ignore').strip()
            if not line:
                continue
            p = line.split()
            if p[0] == 'DATA':
                hdr['DATA'] = p[1]; break
            hdr[p[0]] = p[1:]
        n = int(hdr['POINTS'][0])
        dt = np.dtype([(fl, '<f4') for fl in hdr['FIELDS']])
        buf = np.frombuffer(f.read(n*dt.itemsize), dtype=dt, count=n)
        return np.stack([buf['x'], buf['y'], buf['z']], 1).astype(np.float64)

M = read_pcd(MAP_PCD)
M = M[np.isfinite(M).all(1)]
print(f"map n={len(M)} bbox x[{M[:,0].min():.0f},{M[:,0].max():.0f}] "
      f"y[{M[:,1].min():.0f},{M[:,1].max():.0f}] z[{M[:,2].min():.0f},{M[:,2].max():.0f}]")

from scipy.spatial import cKDTree
sub = M[::max(1, len(M)//300000)]
tree = cKDTree(sub)

bg = rosbag.Bag(BAG)
poses = []
for _, m, _ in bg.read_messages(topics=["/aft_mapped_to_init"]):
    pp = m.pose.pose.position
    poses.append([m.header.stamp.to_sec(), pp.x, pp.y, pp.z])
bg.close()
poses = np.array(poses)
print(f"bag poses n={len(poses)}")

# 重新扫描，取第 DN 帧 cloud（/cloud_registered 已是该会话 world 系）
bg = rosbag.Bag(BAG)
i = 0
for _, m, _ in bg.read_messages(topics=["/cloud_registered"]):
    if i == DN:
        n, ps = m.width*m.height, m.point_step
        dt = np.dtype({"names": [f.name for f in m.fields],
                       "formats": ["<f4"]*len(m.fields),
                       "offsets": [f.offset for f in m.fields], "itemsize": ps})
        raw = np.frombuffer(m.data, dtype=dt, count=n)
        C = np.stack([raw["x"], raw["y"], raw["z"]], 1).astype(np.float64)
        C = C[np.isfinite(C).all(1)]
        tc = m.header.stamp.to_sec()
        break
    i += 1
bg.close()

print(f"\n第 {DN} 帧 cloud n={len(C)} bbox x[{C[:,0].min():.0f},{C[:,0].max():.0f}] "
      f"y[{C[:,1].min():.0f},{C[:,1].max():.0f}] z[{C[:,2].min():.1f},{C[:,2].max():.1f}]")
print(f"该帧时刻 {tc:.1f}")

dd, _ = tree.query(C)
for th in (0.2, 0.3, 0.6, 1.0, 2.0):
    print(f"  直接对地图 NN < {th}m: {(dd<th).mean()*100:5.1f}%   ({int((dd<th).sum())} pts)")
print(f"  NN median = {np.median(dd):.2f} m")
