#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ENU<->map 刚体拟合 + CAN 0x601 GPS 解码（离线 / 在线共用同一口径）。

为什么单独抽出来：
  * 定位端 `map_localizer.py::_fit_gnss` 已经用「ENU 位置 vs map 位置」拟合刚体，
    并学习 GPS 航向约定（sign ±1 / bias），不硬编码罗盘/ENU。建图后处理也要用
    同一套数学把 GPS 轨迹投到 map 系里做真值叠加，所以抽成纯 numpy 模块，
    离线脚本和在线节点可以共用，避免两套公式各说各话。
  * 只依赖 numpy，不需要 ROS，可在本机 / 车机 py3.6 直接跑。

坐标系约定（与 map_localizer 完全一致）：
  p_map = R(yaw)·p_enu + t          （z 不参与，2D 刚体）
  map 系航向：0 = +x，逆时针为正。
  ENU：x=东、y=北。

CAN 0x601 帧（48 字节 CAN-FD）字段（与 viz_recorder.py 一致）：
  speed   = uint16(d[0:2])  * 0.01     m/s
  yawrate = int16 (d[6:8])  * 0.001    rad/s
  E       = int32 (d[12:16])* 0.001    m
  N       = int32 (d[16:20])* 0.001    m
  H       = int32 (d[20:24])* 0.0001   度
  帧长 dlc < 24 直接丢弃。
"""
import math
import os
import struct

import numpy as np

# WGS-84 / ENU 原点（与 viz_recorder.py 一致；车机 0x602 没数据时用它兜底）
LAT0 = 30.3037208
LON0 = 120.5957331
WGS_A = 6378137.0
WGS_F = 1.0 / 298.257223563
E2 = WGS_F * (2.0 - WGS_F)


# --------------------------------------------------------------------------- #
# 0x601 解码
# --------------------------------------------------------------------------- #
def decode_601(data):
    """把一帧 0x601 的原始字节解成 dict；长度不足返回 None。"""
    if data is None or len(data) < 24:
        return None
    try:
        speed = struct.unpack("<H", bytes(data[0:2]))[0] * 0.01
        yawrate = struct.unpack("<h", bytes(data[6:8]))[0] * 0.001
        e = struct.unpack("<i", bytes(data[12:16]))[0] * 0.001
        n = struct.unpack("<i", bytes(data[16:20]))[0] * 0.001
        h = struct.unpack("<i", bytes(data[20:24]))[0] * 0.0001
    except Exception:
        return None
    return {"E": e, "N": n, "H": h, "speed": speed, "yawrate": yawrate}


def _hex_to_bytes(tok):
    tok = tok.strip()
    if "#" in tok:                       # candump -l/-L:  601#AABBCC...
        tok = tok.split("#", 1)[1]
    return bytearray(int(tok[i:i + 2], 16) for i in range(0, len(tok) - 1, 2))


def parse_can601(path):
    """解析 candump 日志，返回 [(t, E, N, H, speed, yawrate), ...]。

    兼容三种常见落盘格式：
      1) candump -l / -L :  ``(1795444175.123456) can0 601#AABB...``   ← 有绝对时间戳
      2) candump 普通输出:  ``can0 601 [48] AA BB ...``                ← 无时间戳（t=None）
      3) 已解码 CSV       :  ``t,E,N,H[,speed[,yawrate]]`` 或带表头
    t 为 None 时，调用方按"序号"对齐（无法与 LIO 做时间配对，只能看形状）。
    """
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # ---- 格式 3：CSV ----
            if "," in line and "#" not in line and "[" not in line:
                parts = line.split(",")
                try:
                    vals = [float(x) for x in parts]
                except ValueError:
                    continue                  # 表头行
                if len(vals) >= 4:
                    t = vals[0]
                    spd = vals[4] if len(vals) > 4 else 0.0
                    yr = vals[5] if len(vals) > 5 else 0.0
                    rows.append((t, vals[1], vals[2], vals[3], spd, yr))
                continue
            toks = line.split()
            # 找到 CAN id 是 601 的那个 token
            data = None
            t = None
            # 格式 1：首 token 是 (时间戳)
            if toks[0].startswith("("):
                t = float(toks[0].strip("()"))
                # 形如 (ts) can0 601#hex
                for tk in toks[1:]:
                    if tk.startswith("601#"):
                        data = _hex_to_bytes(tk)
                        break
                    if tk.split("#")[0].lower() in ("601", "0x601"):
                        data = _hex_to_bytes(tk)
                        break
            else:
                # 格式 2：can0 601 [48] b0 b1 ...
                for i, tk in enumerate(toks):
                    if tk.lower() in ("601", "0x601"):
                        # 后续 token 里，'[48]' 后跟字节
                        rest = toks[i + 1:]
                        if rest and rest[0].startswith("["):
                            dlc = int(rest[0].strip("[]"))
                            byte_toks = rest[1:1 + dlc]
                            try:
                                data = bytearray(int(b, 16) for b in byte_toks)
                            except ValueError:
                                data = None
                        break
            if data is None:
                continue
            d = decode_601(data)
            if d is None:
                continue
            rows.append((t, d["E"], d["N"], d["H"], d["speed"], d["yawrate"]))
    return rows


# --------------------------------------------------------------------------- #
# ENU <-> map 刚体拟合（与 map_localizer._fit_gnss 同口径）
# --------------------------------------------------------------------------- #
def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fit_enu_to_map(P_enu, Q_map, hd=None, robust=True):
    """用（GPS ENU 位置, map 位置）拟合 p_map = R·p_enu + t，并学习航向约定。

    参数
    ----
    P_enu : (N,2) ENU (E,N)
    Q_map : (N,2) map (x,y)，与 P_enu 逐行对应（同一条轨迹的时间配对点）
    hd    : 可选 [(yaw_gnss_rad, yaw_map_rad), ...]，用于学习航向 sign/bias
    robust: True 时按残差剔除最差 10% 再拟合一次（抗 GPS 跳点）

    返回 dict：R(2x2), t(2,), yaw_deg, n, rms, yaw_sign, yaw_bias,
              yaw_rms_deg, yaw_n；样本不足返回 None。
    """
    P = np.asarray(P_enu, dtype=np.float64)
    Q = np.asarray(Q_map, dtype=np.float64)
    if len(P) < 3:
        return None
    keep = np.ones(len(P), dtype=bool)
    fit = None
    for _ in range(2 if robust else 1):
        if keep.sum() < 3:
            break
        fit = _fit_once(P[keep], Q[keep], hd)
        if fit is None or not robust:
            break
        # 计算残差，剔除最差 10%
        res = Q[keep] - (P[keep].dot(fit["R"].T) + fit["t"])
        r = np.linalg.norm(res, axis=1)
        thr = np.percentile(r, 90)
        new_keep = keep.copy()
        idx = np.where(keep)[0]
        new_keep[idx[r > thr]] = False
        if new_keep.sum() == keep.sum() or new_keep.sum() < 3:
            break
        keep = new_keep
    return fit


def _fit_once(P, Q, hd):
    c = P.mean(axis=0)
    d = Q.mean(axis=0)
    Pc = P - c
    Qc = Q - d
    num = float(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0]))
    den = float(np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1]))
    yaw = math.atan2(num, den) if (abs(num) + abs(den)) > 1e-12 else 0.0
    cs, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[cs, -sn], [sn, cs]], dtype=np.float64)
    t = d - R.dot(c)
    res = Q - (P.dot(R.T) + t)
    rms = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
    yaw_sign, yaw_bias, yaw_rms, yaw_n = 1.0, 0.0, 0.0, 0
    if hd and len(hd) >= 5:
        best = None
        for sign in (1.0, -1.0):
            diffs = [_wrap_pi(phi - sign * psi) for psi, phi in hd]
            s = sum(math.sin(x) for x in diffs)
            c2 = sum(math.cos(x) for x in diffs)
            bias = math.atan2(s, c2)
            resid = [_wrap_pi(x - bias) for x in diffs]
            rr = float(np.sqrt(np.mean([x * x for x in resid])))
            if best is None or rr < best[2]:
                best = (sign, bias, rr)
        yaw_sign, yaw_bias, yaw_rms = best
        yaw_n = len(hd)
    return {"R": R, "t": t, "yaw_deg": math.degrees(yaw), "n": len(P), "rms": rms,
            "yaw_sign": yaw_sign, "yaw_bias": yaw_bias,
            "yaw_rms_deg": math.degrees(yaw_rms), "yaw_n": yaw_n}


def apply_fit(fit, enu_xy):
    """把 ENU 坐标 (N,2) 或 (2,) 投到 map 系。"""
    a = np.asarray(enu_xy, dtype=np.float64)
    return a.dot(fit["R"].T) + fit["t"]


def enu_to_geodetic(e, n, up=0.0):
    """ENU(m) -> (lat, lon, h) 度/米。与 viz_recorder 同口径。"""
    phi = math.radians(LAT0)
    lam = math.radians(LON0)
    sinp, cosp = math.sin(phi), math.cos(phi)
    sinl, cosl = math.sin(lam), math.cos(lam)
    Nrad = WGS_A / math.sqrt(1.0 - E2 * sinp * sinp)
    x0 = Nrad * cosp * cosl
    y0 = Nrad * cosp * sinl
    z0 = Nrad * (1.0 - E2) * sinp
    p = -sinl * e - sinp * cosl * n + cosp * cosl * up
    q = cosl * e - sinp * sinl * n + cosp * sinl * up
    r = cosp * n + sinp * up
    x, y, z = x0 + p, y0 + q, z0 + r
    lon = math.atan2(y, x)
    rxy = math.sqrt(x * x + y * y)
    lat = math.atan2(z, rxy * (1.0 - E2))
    h = 0.0
    for _ in range(6):
        nn = WGS_A / math.sqrt(1.0 - E2 * math.sin(lat) ** 2)
        h = rxy / math.cos(lat) - nn
        lat = math.atan2(z, rxy * (1.0 - E2 * nn / (nn + h)))
    return math.degrees(lat), math.degrees(lon), h


def geodetic_to_enu(lat, lon, h=0.0):
    """(lat,lon,h) -> ENU(m)，与 enu_to_geodetic 互逆。"""
    phi = math.radians(lat)
    lam = math.radians(lon)
    phi0 = math.radians(LAT0)
    lam0 = math.radians(LON0)
    sinp, cosp = math.sin(phi), math.cos(phi)
    sinl, cosl = math.sin(lam), math.cos(lam)
    N = WGS_A / math.sqrt(1.0 - E2 * sinp * sinp)
    x = (N + h) * cosp * cosl
    y = (N + h) * cosp * sinl
    z = (N * (1.0 - E2) + h) * sinp
    sinp0, cosp0 = math.sin(phi0), math.cos(phi0)
    sinl0, cosl0 = math.sin(lam0), math.cos(lam0)
    N0 = WGS_A / math.sqrt(1.0 - E2 * sinp0 * sinp0)
    x0 = N0 * cosp0 * cosl0
    y0 = N0 * cosp0 * sinl0
    z0 = N0 * (1.0 - E2) * sinp0
    dx, dy, dz = x - x0, y - y0, z - z0
    e = -sinl0 * dx + cosl0 * dy
    n = -sinp0 * cosl0 * dx - sinp0 * sinl0 * dy + cosp0 * dz
    u = cosp0 * cosl0 * dx + cosp0 * sinl0 * dy + sinp0 * dz
    return e, n, u


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python3 gnss_align.py <candump文件或csv>")
        sys.exit(1)
    rows = parse_can601(sys.argv[1])
    print("解析到 %d 帧 0x601" % len(rows))
    if rows:
        print("前 3 帧:", rows[:3])
        E = np.array([r[1] for r in rows])
        N = np.array([r[2] for r in rows])
        print("E[%.1f,%.1f] N[%.1f,%.1f]" % (E.min(), E.max(), N.min(), N.max()))
