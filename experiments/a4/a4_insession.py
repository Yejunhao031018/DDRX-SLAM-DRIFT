#!/usr/bin/env python3
"""A4（会话内版本）：盆地半径是【地点属性】还是【时刻属性】？

对 loc_robust.bag 的每一帧测 ICP 收敛盆地（沿航向/横向的 50% 恢复点），
然后按【物理位置】把 revisits 配对（同地点、>=15s 间隔），检验：
  - 同一位置的 rho 是否稳定？（配对差 / 相关系数 / ICC）
  - 若稳定 -> 盆地是位置属性，跨会话复用有希望（必要前提）
  - 若不稳定 -> 盆地是"每次经过随机"，BCR 的多假设前提塌

同时输出 rho 的全局分位数，作为 BCR 种子数 K 的输入。
用法: a4_insession.py MAP CACHE BAG OUT STRIDE NPROC [BASE_MAX]
"""
import numpy as np, os, json, sys, rosbag
import multiprocessing as mp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline

MAP_DIR = sys.argv[1]; CACHE = sys.argv[2]; BAG = sys.argv[3]; OUT = sys.argv[4]
STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 4
NPROC  = int(sys.argv[6]) if len(sys.argv) > 6 else 12
BASE_MAX = float(sys.argv[7]) if len(sys.argv) > 7 else 0.12

OFFS = np.arange(0.1, 2.45, 0.1)   # 与 exp24 一致
_G = {}

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)

def icp(src, mpts, mnrm, tree, T0, max_dist=0.6, iters=30):
    R, t = T0[:3,:3].copy(), T0[:3,3].copy()
    for _ in range(iters):
        p = (R@src.T).T + t
        d, idx = tree.query(p)
        mask = d < max_dist
        if mask.sum() < 30: break
        q, n, pp = mpts[idx[mask]], mnrm[idx[mask]], p[mask]
        J = np.zeros((len(pp),6)); J[:,:3] = np.cross(pp,n); J[:,3:] = n
        b = np.einsum("ij,ij->i", n, (q-pp))
        xa, *_ = np.linalg.lstsq(J, b, rcond=1e-6)
        R = rodrigues(xa[:3]) @ R; t = t + xa[3:]
    return np.vstack([np.hstack([R, t.reshape(3,1)]), [0,0,0,1]])

def _init(mpts, mnrm):
    _G["mpts"], _G["mnrm"], _G["tree"] = mpts, mnrm, cKDTree(mpts)

def work(job):
    tk, Tk, src, speed, x, y, yaw = job
    mpts, mnrm, tree = _G["mpts"], _G["mnrm"], _G["tree"]
    Tb = icp(src, mpts, mnrm, tree, Tk.copy())
    base = float(np.linalg.norm((Tb @ np.linalg.inv(Tk))[:3,3]))
    if base > BASE_MAX:
        return None
    hd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    rec = dict(tk=float(tk), x=float(x), y=float(y), yaw=float(yaw),
               speed=float(speed), base=base, n=int(len(src)))
    for tag, dirv in [("along", hd), ("lat", np.array([-hd[1], hd[0], 0.0]))]:
        rec[f"rec_{tag}"] = []
        for d in OFFS:
            T0 = Tk.copy(); T0[:3,3] = T0[:3,3] + dirv*d
            To = icp(src, mpts, mnrm, tree, T0)
            e = float(np.linalg.norm((To @ np.linalg.inv(Tk))[:3,3]))
            rec[f"rec_{tag}"].append(1.0 if e < 0.15 else 0.0)
    return rec

def rho50(recs):
    """50% 恢复点；全恢复 -> 2.5（右删失），从不恢复 -> 0.1"""
    pr = np.array(recs, float)
    idx = np.where(pr <= 0.5)[0]
    if len(idx) == 0: return 2.5
    j = idx[0]
    if j == 0: return float(OFFS[0])
    f = (pr[j-1]-0.5)/(pr[j-1]-pr[j]+1e-9)
    return float(OFFS[j-1] + f*(OFFS[j]-OFFS[j-1]))

if __name__ == "__main__":
    z = np.load(CACHE); mpts, mnrm = z["pts"], z["nrm"]
    print(f"map pts={len(mpts)}", flush=True)

    bag = rosbag.Bag(BAG)
    ot, op, oq, clouds = [], [], [], []
    for topic, msg, t in bag.read_messages(topics=["/aft_mapped_to_init", "/cloud_registered"]):
        if topic.endswith("aft_mapped_to_init"):
            pp, qq = msg.pose.pose.position, msg.pose.pose.orientation
            ot.append(t.to_sec()); op.append([pp.x,pp.y,pp.z]); oq.append([qq.x,qq.y,qq.z,qq.w])
        else:
            n, ps = msg.width*msg.height, msg.point_step
            dt = np.dtype({"names":[f.name for f in msg.fields],
                           "formats":["<f4"]*len(msg.fields),
                           "offsets":[f.offset for f in msg.fields], "itemsize":ps})
            raw = np.frombuffer(msg.data, dtype=dt, count=n)
            xyz = np.stack([raw["x"],raw["y"],raw["z"]],1).astype(np.float64)
            xyz = xyz[np.isfinite(xyz).all(1)]
            clouds.append((t.to_sec(), xyz))
    bag.close()
    ot, op, oq = np.array(ot), np.array(op), np.array(oq)
    t0 = ot[0]; tr = ot - t0
    print(f"odom {len(ot)} cloud {len(clouds)} dur={tr[-1]:.1f}s", flush=True)

    cs_t = [CubicSpline(tr, op[:,i]) for i in range(3)]
    rv = Rot.from_quat(oq).as_rotvec()
    cs_r = [CubicSpline(tr, rv[:,i]) for i in range(3)]

    def pose_at(x):
        x = np.clip(x, 0, tr[-1]); T = np.eye(4)
        T[:3,:3] = Rot.from_rotvec([c(x) for c in cs_r]).as_matrix()
        T[:3,3] = [c(x) for c in cs_t]; return T

    def vel_at(x, e=0.01):
        x = np.clip(x, e, tr[-1]-e)
        return (np.array([c(x+e) for c in cs_t]) - np.array([c(x-e) for c in cs_t]))/(2*e)

    jobs = []
    for ci in range(0, len(clouds), STRIDE):
        tc, xyz_w = clouds[ci]
        tk = tc - t0
        if tk < 1.0 or tk > tr[-1]-1.0: continue
        Tk = pose_at(tk)
        v = vel_at(tk); speed = float(np.linalg.norm(v[:2]))
        if speed < 0.3: continue
        hd = v[:2]/np.linalg.norm(v[:2])
        yaw = float(np.arctan2(hd[1], hd[0]))
        src = (Tk[:3,:3].T @ (xyz_w - Tk[:3,3]).T).T
        if len(src) > 2200: src = src[::max(1, len(src)//2200)]
        if len(src) < 100: continue
        jobs.append((tk, Tk, src, speed, float(Tk[0,3]), float(Tk[1,3]), yaw))
    print(f"候选帧 {len(jobs)}", flush=True)

    rows = []
    with mp.Pool(NPROC, initializer=_init, initargs=(mpts, mnrm)) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs, chunksize=2)):
            if r is not None: rows.append(r)
            if (k+1) % 50 == 0: print(f"  {k+1}/{len(jobs)} ok={len(rows)}", flush=True)
    rows.sort(key=lambda r: r["tk"])
    for r in rows:
        r["rho_along"] = rho50(r["rec_along"])
        r["rho_lat"]   = rho50(r["rec_lat"])
    json.dump(dict(offs=OFFS.tolist(), rows=rows, bag=os.path.basename(BAG),
                   map=os.path.basename(MAP_DIR)), open(OUT,"w"), indent=1)
    print(f"\n完成 {len(rows)} 帧 -> {OUT}")
    for tag in ("along","lat"):
        ra = np.array([r[f"rho_{tag}"] for r in rows])
        print(f"rho_{tag}: q10/q25/q50/q75/q90 = "
              f"{np.percentile(ra,10):.2f}/{np.percentile(ra,25):.2f}/{np.median(ra):.2f}/"
              f"{np.percentile(ra,75):.2f}/{np.percentile(ra,90):.2f}  cens(>=2.49)={int((ra>=2.49).sum())}")
