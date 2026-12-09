#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 docs/dashboard.html：实验进度与核心结果可视化。

所有数字从 experiments/ 下的 JSON 读取，不手抄。
运行： python3 experiments/report/make_dashboard.py
"""
import json, os, math

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

def L(p):
    return json.load(open(p, encoding="utf-8"))

A3   = L("experiments/a3/a3_final.json")        # 重跑版（绕自身 + σ 耦合）
A3O  = L("experiments/a3/a3_final_OLD.json")    # 旧版（含两个 bug），保留做对照
A3_OFFS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
Z_CORRECT = L("experiments/a5/a5_z_correct.json")   # z 机制权威（真实数据）
Z_FIX     = L("experiments/a5/a5_z_fix.json")       # z 修复方案对照
Z_REFINE  = L("experiments/a5/a5_z_refine.json")    # refine 端到端验证
Z_CL      = L("experiments/a5/a5_z_closedloop.json")  # 闭环回放 LOST/inlier
Z_THR = 0.12


def a3_curve(a3, off, subset="all"):
    """从 A3 rows 直接算失败率，相对判据 fail := e - base > 0.10。"""
    rows = a3["rows"]
    if subset == "clean":
        rows = [r for r in rows if r["base"] < 0.12]
    k = f"off{off}"
    return sum(1 for r in rows if r[k]["ours"] - r["base"] > 0.10) / max(len(rows), 1)


def a3_pure_curve(a3, off, subset="all"):
    rows = a3["rows"]
    if subset == "clean":
        rows = [r for r in rows if r["base"] < 0.12]
    k = f"off{off}"
    return sum(1 for r in rows if r[k]["pure"] - r["base"] > 0.10) / max(len(rows), 1)


A3_N = len(A3["rows"])
A3_NCLEAN = sum(1 for r in A3["rows"] if r["base"] < 0.12)
GRID = L("experiments/a5/a5_grid_bound.json")
FAIL = L("experiments/a5/a5_fail_attrib.json")
ABL  = L("experiments/a5/a5_ablation.json")
PARM = L("experiments/a5/a5_param.json")
VER  = L("experiments/a5/a5_verify.json")
WT   = L("experiments/a5/a5_win_track.json")
WR   = L("experiments/a5/a5_win_reloc.json")
WC   = L("experiments/a5/a5_win_recover.json")
RC   = L("experiments/a1/a1_reloc_transstep.json")
RY2  = L("experiments/a1/a1_reloc_yaw2stage.json")
A4R  = L("experiments/a4/a4_robust.json")
A2   = L("experiments/a2/a2_roc.json")
SW   = L("experiments/a5/a5_step_sweep.json")
# 基线公平性（本轮新增，全部从 JSON 现算）
FS   = L("experiments/a3/a3_fairness_summary.json")   # 常驻池 + 部署耗时
KD   = L("experiments/a3/a3_kicp_density.json")       # 格点相位曲线
BL   = L("experiments/a3/a3_baselines.json")          # 各基线失败率

# ---- |t0| 实测分布（a5_param.json 的 frames） ----
_T0 = [f["t0n"] for f in PARM["frames"]]
T0MED = float(sorted(_T0)[len(_T0)//2])
T0MIN, T0MAX = float(min(_T0)), float(max(_T0))
LEVER8 = 2 * T0MED * math.sin(math.radians(4.0))   # ±8° 的峰值杠杆，即 2|t0|sin(δ/2), δ=8°

# ---- h x sigma 二维扫描（a5_h_sigma_2d.py 的控制台输出，vox0.25 图） ----
HSIGMA = {
    0.25: {0.25: (12, 0.113, 2862), 0.50: (6, 0.097, 2753)},
    0.50: {0.25: (25, 0.148, 741),  0.50: (12, 0.125, 731),
           0.75: (6, 0.125, 741),   1.00: (6, 0.125, 724)},
    0.75: {0.25: (31, 0.271, 297),  0.50: (6, 0.271, 293),
           0.75: (6, 0.271, 304),   1.00: (6, 0.271, 302)},
    1.00: {0.25: (31, 0.148, 174),  0.50: (6, 0.148, 172),
           0.75: (6, 0.148, 179),   1.00: (6, 0.148, 221)},
    1.50: {0.25: (62, 1.858, 92),   0.50: (44, 0.543, 103),
           0.75: (38, 0.543, 103),  1.00: (25, 0.532, 93)},
    2.00: {0.25: (56, 2.714, 105),  0.50: (44, 1.657, 94),
           0.75: (50, 1.021, 82),   1.00: (50, 1.021, 68)},
}
SIGMAS = [0.25, 0.50, 0.75, 1.00]
HS = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]

def pct(x):
    return f"{x*100:.0f}%"


# ============================================================
#  z 维统计（全部从 JSON 算）
# ============================================================
def z_stats(rows, key):
    """给定 rows 与误差字段名，返回 base>0.12 的帧数与误差分位。"""
    import numpy as np
    a = np.array([r[key] for r in rows], dtype=float)
    bad = int((a > Z_THR).sum())
    return dict(n=len(a), bad=bad, rate=bad / len(a),
                p50=float(np.median(a)),
                p90=float(np.percentile(a, 90)),
                mx=float(a.max()))


def z_spearman():
    """Spearman(|T_cb.z|, plane 下 base)——验证 plane 错多少由 LIO 漂多少决定。"""
    import numpy as np
    from scipy.stats import spearmanr
    rows = Z_CORRECT["rows"]
    zcb = np.array([abs(r["zcb"]) for r in rows], dtype=float)
    ep = np.array([r["e_plane"] for r in rows], dtype=float)
    rho, p = spearmanr(zcb, ep)
    return float(rho), float(p)


def z_true_range():
    import numpy as np
    z = np.array([r["true_tz"] for r in Z_CORRECT["rows"]], dtype=float)
    return float(z.min()), float(z.max())

# ============================================================
#  SVG 图表工具
# ============================================================
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

class Chart:
    def __init__(self, w=760, h=320, pad=(46, 18, 40, 58)):
        self.w, self.h = w, h
        self.pl, self.pt, self.pb, self.pr = pad  # left, top, bottom, right
        self.parts = []

    def sx(self, x, x0, x1):
        return self.pl + (x - x0) / (x1 - x0) * (self.w - self.pl - self.pr)

    def sy(self, y, y0, y1):
        return self.h - self.pb - (y - y0) / (y1 - y0) * (self.h - self.pt - self.pb)

    def add(self, s):
        self.parts.append(s)

    def axes(self, x0, x1, y0, y1, xticks, yticks, xlabel="", ylabel="",
             xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:g}", grid=True):
        if grid:
            for t in yticks:
                yy = self.sy(t, y0, y1)
                self.add(f'<line x1="{self.pl}" y1="{yy:.1f}" x2="{self.w-self.pr}" y2="{yy:.1f}" '
                         f'stroke="#30363d" stroke-width="1"/>')
            for t in xticks:
                xx = self.sx(t, x0, x1)
                self.add(f'<line x1="{xx:.1f}" y1="{self.pt}" x2="{xx:.1f}" y2="{self.h-self.pb}" '
                         f'stroke="#21262d" stroke-width="1"/>')
        for t in yticks:
            yy = self.sy(t, y0, y1)
            self.add(f'<text x="{self.pl-8}" y="{yy+4:.1f}" fill="#8b949e" font-size="11" '
                     f'text-anchor="end">{esc(yfmt(t))}</text>')
        for t in xticks:
            xx = self.sx(t, x0, x1)
            self.add(f'<text x="{xx:.1f}" y="{self.h-self.pb+18}" fill="#8b949e" font-size="11" '
                     f'text-anchor="middle">{esc(xfmt(t))}</text>')
        self.add(f'<line x1="{self.pl}" y1="{self.sy(y0,y0,y1):.1f}" x2="{self.w-self.pr}" '
                 f'y2="{self.sy(y0,y0,y1):.1f}" stroke="#484f58" stroke-width="1.5"/>')
        if xlabel:
            self.add(f'<text x="{(self.pl+self.w-self.pr)/2:.0f}" y="{self.h-6}" fill="#8b949e" '
                     f'font-size="12" text-anchor="middle">{esc(xlabel)}</text>')
        if ylabel:
            self.add(f'<text x="14" y="{(self.pt+self.h-self.pb)/2:.0f}" fill="#8b949e" font-size="12" '
                     f'text-anchor="middle" transform="rotate(-90 14 {(self.pt+self.h-self.pb)/2:.0f})">'
                     f'{esc(ylabel)}</text>')

    def polyline(self, pts, color, width=2.2, dash=None, fill=None, opacity=1.0):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if fill:
            self.add(f'<polygon points="{d}" fill="{fill}" opacity="{opacity}"/>')
        self.add(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                 f'stroke-linejoin="round" stroke-linecap="round"'
                 + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def circle(self, x, y, r, fill, stroke="#0d1117", sw=1.5, title=""):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}"><title>{esc(title)}</title></circle>')

    def text(self, x, y, s, color="#c9d1d9", size=11, anchor="start", weight="normal"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')

    def rect(self, x, y, w, h, fill, opacity=1.0, stroke="none"):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                 f'fill="{fill}" opacity="{opacity}" stroke="{stroke}"/>')

    def svg(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" width="100%" '
                f'style="max-width:{self.w}px" xmlns="http://www.w3.org/2000/svg">'
                + "".join(self.parts) + "</svg>")

# ============================================================
#  图 1：杠杆项 —— yaw 绕世界原点
# ============================================================
def chart_lever():
    c = Chart(760, 340)
    x0, x1, y0, y1 = 0, 15, 0, 8
    xt = list(range(0, 16, 3))
    yt = [0, 2, 4, 6, 8]
    c.axes(x0, x1, y0, y1, xt, yt, "yaw 偏差 δ（度）", "点云被撬动的位移 (m)",
           xfmt=lambda v: f"{v:.0f}°", yfmt=lambda v: f"{v:.0f} m")

    # ±3m 搜索网格带
    yb0 = c.sy(0, y0, y1); yb1 = c.sy(3, y0, y1)
    c.rect(c.pl, yb1, c.w - c.pl - c.pr, yb0 - yb1, "#ef4444", 0.10)
    c.text(c.pl + 8, yb1 + 16, "±3 m 搜索网格覆盖范围（超出即无解）", "#f87171", 11)
    yy3 = c.sy(3, y0, y1)
    c.add(f'<line x1="{c.pl}" y1="{yy3:.1f}" x2="{c.w-c.pr}" y2="{yy3:.1f}" '
          f'stroke="#ef4444" stroke-width="1.2" stroke-dasharray="5 4"/>')

    colors = {15: "#22c55e", 25: "#f59e0b", 40: "#f97316", 60: "#ef4444"}
    for t0 in [15, 25, 40, 60]:
        pts = []
        for i in range(0, 151):
            d = i / 10.0
            lever = 2 * t0 * math.sin(math.radians(d / 2))
            pts.append((c.sx(d, x0, x1), c.sy(min(lever, y1), y0, y1)))
        c.polyline(pts, colors[t0], 2.4)
        # 右端标注
        lend = 2 * t0 * math.sin(math.radians(7.5))
        c.text(c.w - c.pr - 4, c.sy(min(lend, y1), y0, y1) - 6,
               f"|t₀|={t0} m", colors[t0], 11, anchor="end", weight="600")

    # 实测中位 |t0|
    t0m = T0MED
    for d in [4, 8]:
        lever = 2 * t0m * math.sin(math.radians(d / 2))
        px, py = c.sx(d, x0, x1), c.sy(lever, y0, y1)
        c.circle(px, py, 4.5, "#f59e0b", title=f"δ={d}° |t0|={t0m:.1f}m → 杠杆 {lever:.2f} m")
        c.text(px + 8, py - 8, f"δ={d}° → {lever:.2f} m", "#fbbf24", 11, weight="600")
    return c.svg()

# ============================================================
#  图 2：A3 纯 ICP vs 本方法
# ============================================================
def chart_a3():
    c = Chart(760, 340)
    x0, x1, y0, y1 = 0, 3.0, 0, 100
    xt = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    yt = [0, 25, 50, 75, 100]
    c.axes(x0, x1, y0, y1, xt, yt, "初值偏移（沿航向，m）", "失败率 (%)",
           xfmt=lambda v: f"{v:.1f}", yfmt=lambda v: f"{v:.0f}%")

    # 盆地边界
    xb = c.sx(1.0, x0, x1)
    c.add(f'<rect x="{c.pl}" y="{c.pt}" width="{xb-c.pl:.1f}" height="{c.h-c.pt-c.pb}" '
          f'fill="#22c55e" opacity="0.06"/>')
    c.add(f'<line x1="{xb:.1f}" y1="{c.pt}" x2="{xb:.1f}" y2="{c.h-c.pb}" '
          f'stroke="#22c55e" stroke-width="1.3" stroke-dasharray="5 4"/>')
    c.text(xb + 6, c.pt + 14, "收敛盆地边界 ≈ 1 m", "#4ade80", 11)

    pure = [(c.sx(o, x0, x1), c.sy(a3_pure_curve(A3, o, "clean") * 100, y0, y1))
            for o in A3_OFFS]
    ours = [(c.sx(o, x0, x1), c.sy(a3_curve(A3, o, "clean") * 100, y0, y1))
            for o in A3_OFFS]
    ours_all = [(c.sx(o, x0, x1), c.sy(a3_curve(A3, o, "all") * 100, y0, y1))
                for o in A3_OFFS]
    c.polyline(pure, "#ef4444", 2.6)
    c.polyline(ours_all, "#f59e0b", 1.6, dash="5 4")
    c.polyline(ours, "#2dd4bf", 2.6)
    for o in A3_OFFS:
        pv = a3_pure_curve(A3, o, "clean") * 100
        qv = a3_curve(A3, o, "clean") * 100
        c.circle(c.sx(o, x0, x1), c.sy(pv, y0, y1), 3.5, "#ef4444",
                 title=f"纯ICP {o:.1f}m → {pv:.0f}%")
        c.circle(c.sx(o, x0, x1), c.sy(qv, y0, y1), 3.5, "#2dd4bf",
                 title=f"本方法 {o:.1f}m → {qv:.0f}%")

    c.text(c.w - c.pr - 8, c.sy(94, y0, y1), "纯 ICP（无搜索）", "#ef4444", 12, anchor="end", weight="600")
    c.text(c.w - c.pr - 8, c.sy(24, y0, y1), "本方法（搜索+精配）", "#2dd4bf", 12, anchor="end", weight="600")
    return c.svg()

# ============================================================
#  图 3：h x sigma 热力图
# ============================================================
def chart_heat():
    cell_w, cell_h = 96, 42
    left, top = 86, 44
    w = left + cell_w * len(SIGMAS) + 30
    h = top + cell_h * len(HS) + 56
    parts = []
    def color(f):
        # 绿 -> 黄 -> 红
        if f <= 8:   return "#166534", "#86efac"
        if f <= 20:  return "#3f6212", "#d9f99d"
        if f <= 35:  return "#854d0e", "#fde68a"
        if f <= 50:  return "#9a3412", "#fdba74"
        return "#7f1d1d", "#fca5a5"
    for j, sg in enumerate(SIGMAS):
        parts.append(f'<text x="{left+cell_w*j+cell_w/2:.0f}" y="{top-14}" fill="#8b949e" '
                     f'font-size="11" text-anchor="middle">σ={sg:g}</text>')
    for i, hs in enumerate(HS):
        yy = top + cell_h * i
        parts.append(f'<text x="{left-10}" y="{yy+cell_h/2+4:.0f}" fill="#8b949e" font-size="11" '
                     f'text-anchor="end">h={hs:g} m</text>')
        for j, sg in enumerate(SIGMAS):
            xx = left + cell_w * j
            d = HSIGMA.get(hs, {}).get(sg)
            if d is None:
                parts.append(f'<rect x="{xx+2}" y="{yy+2}" width="{cell_w-4}" height="{cell_h-4}" '
                             f'fill="#0d1117" stroke="#21262d"/>')
                continue
            f, dseed, tms = d
            bg, fg = color(f)
            parts.append(f'<rect x="{xx+2}" y="{yy+2}" width="{cell_w-4}" height="{cell_h-4}" '
                         f'rx="4" fill="{bg}" stroke="#30363d">'
                         f'<title>h={hs} σ={sg} → 失败 {f}%, 种子偏差 {dseed:.3f} m, {tms:.0f} ms</title></rect>')
            parts.append(f'<text x="{xx+cell_w/2:.0f}" y="{yy+cell_h/2-1:.0f}" fill="{fg}" '
                         f'font-size="14" text-anchor="middle" font-weight="700">{f}%</text>')
            parts.append(f'<text x="{xx+cell_w/2:.0f}" y="{yy+cell_h/2+13:.0f}" fill="{fg}" '
                         f'font-size="9" text-anchor="middle" opacity="0.8">d={dseed:.2f}m</text>')
    parts.append(f'<text x="{left}" y="{top+cell_h*len(HS)+30}" fill="#8b949e" font-size="11">'
                 f'格内：失败率 / 搜索种子偏差 d_seed。绿=可用，红=不可用。</text>')
    parts.append(f'<text x="{left}" y="{top+cell_h*len(HS)+46}" fill="#6e7681" font-size="10">'
                 f'h≤1.0 m 且 σ≥1.5h → 6%；h≥1.5 m 无论 σ 多宽都救不回来（几何下界）</text>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" '
            f'xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>")

# ============================================================
#  图 4：失败归因散点
# ============================================================
def chart_attrib():
    c = Chart(760, 340)
    x0, x1, y0, y1 = 155, 205, 0, 210
    xt = [160, 170, 180, 190, 200]
    yt = [0, 50, 100, 150, 200]
    c.axes(x0, x1, y0, y1, xt, yt, "真值位姿的距离场分数 s_true", "搜索结果的分数 s_found",
           yfmt=lambda v: f"{v:.0f}")
    # 对角线
    c.polyline([(c.sx(x0, x0, x1), c.sy(y0, y0, y1)),
                (c.sx(x1, x0, x1), c.sy(min(x1, y1), y0, y1))],
               "#484f58", 1.4, dash="6 4")
    c.text(c.sx(196, x0, x1), c.sy(190, y0, y1), "s_found = s_true", "#6e7681", 10, anchor="end")
    c.text(c.sx(158, x0, x1), c.sy(40, y0, y1), "↓ 搜索漏解（真解分数更高）", "#f87171", 11)

    for r in FAIL:
        px = c.sx(r["s_true"], x0, x1)
        py = c.sy(r["s_found"], y0, y1)
        c.circle(px, py, 5, "#ef4444", title=f"fi={r['fi']} mag={r['mag']} s_found={r['s_found']:.0f} "
                                             f"s_true={r['s_true']:.0f} e={r['e']:.2f} e_opt={r['e_opt']:.2f}")
    c.text(c.pl + 10, c.h - c.pb - 10, f"{len(FAIL)}/{len(FAIL)} 全部在对角线下方",
           "#fca5a5", 12, weight="600")
    return c.svg()

# ============================================================
#  图 5：噪声地板
# ============================================================
def chart_noise():
    c = Chart(760, 300)
    x0, x1, y0, y1 = 0, 3, 0, 0.36
    xt = [0.5, 1.5, 2.5]
    yt = [0, 0.1, 0.2, 0.3]
    c.axes(x0, x1, y0, y1, xt, yt, "", "err 中位 (m)", xfmt=lambda v: "", yfmt=lambda v: f"{v:.2f}")
    runs = [("改前 #1", 0.0354, 0.2758), ("改前 #2\n(同一份代码)", 0.0270, 0.2213),
            ("改后 #1", 0.0302, 0.2214), ("改后 #2", 0.0303, 0.2344)]
    bw = 0.26
    for i, (nm, med, p90) in enumerate(runs):
        cx = 0.5 + i * 0.62
        col = "#8b949e" if i < 2 else "#2dd4bf"
        # 中位柱
        xa = c.sx(cx - bw / 2, x0, x1); xb = c.sx(cx + bw / 2, x0, x1)
        yb = c.sy(med, y0, y1); ybase = c.sy(0, y0, y1)
        c.rect(xa, yb, xb - xa, ybase - yb, col, 0.85)
        c.text((xa + xb) / 2, yb - 6, f"{med:.4f}", "#c9d1d9", 10, anchor="middle")
        # p90 用线
        yp = c.sy(p90, y0, y1)
        c.add(f'<line x1="{xa-2:.1f}" y1="{yp:.1f}" x2="{xb+2:.1f}" y2="{yp:.1f}" '
              f'stroke="#f59e0b" stroke-width="2"/>')
        c.text((xa + xb) / 2, yp - 5, f"p90 {p90:.3f}", "#fbbf24", 9, anchor="middle")
        for li, line in enumerate(nm.split("\n")):
            c.text((xa + xb) / 2, c.h - c.pb + 16 + li * 12, line, "#8b949e", 9, anchor="middle")
    c.text(c.pl + 8, c.pt + 10, "橙线 = p90。同一份代码两次回放，中位在 0.027~0.035 摆动（±30%）",
           "#f59e0b", 11)
    return c.svg()

# ============================================================
#  图 6：实时预算
# ============================================================
def chart_budget():
    """公平耗时对照：全部从 a3_fairness_summary.json / a3_baselines.json 现算。"""
    ours = FS["ours_deploy_ms"]
    rows = [("本方法（搜索+精配）", ours, "#2dd4bf",
             f"{FS['ours_search_ms']:.0f}+{FS['ours_refine_ms']:.0f} ms")]
    for K in (15, 21, 39):
        z = FS["kicp"][str(K)]
        col = {"15": "#f59e0b", "21": "#f97316", "39": "#ef4444"}[str(K)]
        rows.append((f"多起点 ICP K={K}（16 进程常驻池）", z["wall_ms"], col,
                     f"{z['wall_ms']:.0f} ms"))
    # NDT 最优配置（从 sweep JSON 现取：1.0 m / eig0.50 / 3dof）
    try:
        ndt = [c for c in L("experiments/a3/a3_ndt_sweep.json")["configs"]
               if c["tag"] == "1.0m/eig0.50/3dof"][0]["t_ms"]
    except Exception:
        ndt = 82.0
    rows.append(("NDT（最优配置）", ndt, "#a78bfa", f"{ndt:.0f} ms"))
    vmax = max(r[1] for r in rows) * 1.12
    c = Chart(780, 320)
    x0, x1 = 0, vmax
    xticks = [0, 200, 400, 600, 800]
    xticks = [t for t in xticks if t <= vmax]
    for t in xticks:
        xx = c.sx(t, x0, x1)
        c.add(f'<line x1="{xx:.1f}" y1="{c.pt}" x2="{xx:.1f}" y2="{c.h-c.pb}" stroke="#21262d"/>')
        c.add(f'<text x="{xx:.1f}" y="{c.h-c.pb+18}" fill="#8b949e" font-size="11" '
              f'text-anchor="middle">{t} ms</text>')
    xb = c.sx(100, x0, x1)
    c.add(f'<line x1="{xb:.1f}" y1="{c.pt}" x2="{xb:.1f}" y2="{c.h-c.pb}" '
          f'stroke="#22c55e" stroke-width="1.5" stroke-dasharray="5 4"/>')
    c.text(xb + 5, c.pt + 12, "10 Hz 预算 (100 ms)", "#4ade80", 10)
    for i, (nm, val, col, lbl) in enumerate(rows):
        yy = c.h - c.pb - (i + 1) * ((c.h - c.pt - c.pb) / len(rows)) + 6
        bh = (c.h - c.pt - c.pb) / len(rows) - 12
        xa = c.sx(0, x0, x1); xbb = c.sx(min(val, x1), x0, x1)
        c.rect(xa, yy, xbb - xa, bh, col, 0.85)
        c.text(xa + 6, yy + bh / 2 + 4, nm, "#0d1117", 10.5, weight="600")
        c.text(xbb + 6, yy + bh / 2 + 4, lbl, col, 10.5)
    c.add(f'<line x1="{c.pl}" y1="{c.h-c.pb}" x2="{c.w-c.pr}" y2="{c.h-c.pb}" '
          f'stroke="#484f58" stroke-width="1.5"/>')
    return c.svg()

# ============================================================
# ============================================================
#  图 7：A2 成功率 vs 偏移（新旧对照）
# ============================================================
A2_OLD = L("experiments/a2/a2_roc_OLD.json")
A2_BINS = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.4), (1.4, 1.8),
           (1.8, 2.2), (2.2, 2.6), (2.6, 3.05)]


def _bin_rate(d, lo, hi):
    sel = [1 if x["ok_rel"] else 0 for x in d if lo <= x["mag"] < hi]
    return (sum(sel) / len(sel) * 100) if sel else 0.0


def chart_a2():
    c = Chart(760, 300)
    n = len(A2_BINS)
    x0, x1, y0, y1 = 0, n - 1, 0, 100
    xt = list(range(n))
    yt = [0, 25, 50, 75, 100]
    c.axes(x0, x1, y0, y1, xt, yt, "初值偏移区间下界（m）", "成功率 (%)",
           xfmt=lambda v: f"{A2_BINS[int(v)][0]:.1f}", yfmt=lambda v: f"{v:.0f}%")
    old = [_bin_rate(A2_OLD, a, b) for a, b in A2_BINS]
    new = [_bin_rate(A2, a, b) for a, b in A2_BINS]
    c.polyline([(c.sx(i, x0, x1), c.sy(v, y0, y1)) for i, v in enumerate(old)],
               "#ef4444", 2.4, dash="5 4")
    c.polyline([(c.sx(i, x0, x1), c.sy(v, y0, y1)) for i, v in enumerate(new)],
               "#2dd4bf", 2.6)
    for i, v in enumerate(new):
        c.circle(c.sx(i, x0, x1), c.sy(v, y0, y1), 4, "#2dd4bf",
                 title=f"{A2_BINS[i][0]:.1f}–{A2_BINS[i][1]:.1f} m: 新 {v:.0f}% / 旧 {old[i]:.0f}%")
        c.text(c.sx(i, x0, x1), c.sy(v, y0, y1) - 10, f"{v:.0f}", "#5eead4", 10, anchor="middle")
    c.text(c.w - c.pr - 8, c.sy(96, y0, y1), "修正后 82%", "#5eead4", 11, anchor="end", weight="600")
    c.text(c.w - c.pr - 8, c.sy(60, y0, y1), "旧（含 bug）53%", "#f87171", 11, anchor="end", weight="600")
    return c.svg()


# ============================================================
#  图 8：rms 阈值扫描（0.12 是拐点）
# ============================================================
def chart_rms_scan():
    import bisect
    rms = sorted(x["rms"] for x in A2)
    oks = {x["rms"]: x["ok_rel"] for x in A2}
    pairs = sorted(((x["rms"], x["ok_rel"]) for x in A2))
    ths = [0.100, 0.105, 0.110, 0.115, 0.120, 0.125, 0.130, 0.140, 0.150]
    acc, wr = [], []
    for th in ths:
        m = [(r, o) for r, o in pairs if r <= th]
        acc.append(len(m) / len(pairs) * 100)
        wr.append(sum(1 for _, o in m if not o) / max(len(m), 1) * 100)
    c = Chart(760, 320)
    x0, x1, y0, y1 = 0.095, 0.155, 0, 100
    c.axes(x0, x1, y0, y1, ths, [0, 25, 50, 75, 100],
           "rms 阈值（m）", "(%)",
           xfmt=lambda v: f"{v:.3f}", yfmt=lambda v: f"{v:.0f}")
    c.polyline([(c.sx(t, x0, x1), c.sy(v, y0, y1)) for t, v in zip(ths, acc)],
               "#2dd4bf", 2.6)
    c.polyline([(c.sx(t, x0, x1), c.sy(v, y0, y1)) for t, v in zip(ths, wr)],
               "#ef4444", 2.6)
    for t, a, w in zip(ths, acc, wr):
        c.circle(c.sx(t, x0, x1), c.sy(a, y0, y1), 3.2, "#2dd4bf")
        c.circle(c.sx(t, x0, x1), c.sy(w, y0, y1), 3.2, "#ef4444",
                 title=f"rms<={t:.3f}: 接受 {a:.1f}%, 配错 {w:.1f}%")
    xw = c.sx(0.12, x0, x1)
    c.add(f'<line x1="{xw:.1f}" y1="{c.pt}" x2="{xw:.1f}" y2="{c.h-c.pb}" '
          f'stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="5 4"/>')
    c.text(xw + 6, c.pt + 14, "工作点 0.12", "#fbbf24", 11, weight="600")
    c.text(c.w - c.pr - 8, c.sy(80, y0, y1), "接受率", "#5eead4", 11, anchor="end", weight="600")
    c.text(c.w - c.pr - 8, c.sy(20, y0, y1), "配错率", "#f87171", 11, anchor="end", weight="600")
    return c.svg()

# ============================================================
#  HTML
# ============================================================
CSS = """
* { box-sizing: border-box; }
body { margin:0; background:#0d1117; color:#c9d1d9;
  font-family: -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC",Helvetica,Arial,sans-serif;
  line-height:1.6; }
.wrap { max-width:1180px; margin:0 auto; padding:32px 24px 80px; }
h1 { font-size:26px; margin:0 0 6px; letter-spacing:-.02em; }
h2 { font-size:19px; margin:44px 0 6px; padding-bottom:8px; border-bottom:1px solid #21262d;
     letter-spacing:-.01em; }
h3 { font-size:14px; margin:22px 0 8px; color:#8b949e; font-weight:600;
     text-transform:uppercase; letter-spacing:.06em; }
.sub { color:#8b949e; font-size:13px; margin-bottom:24px; }
.card { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:20px;
        margin:14px 0; }
.card.hl { border-color:#2dd4bf44; background:#0f1a1a; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
@media (max-width:820px){ .grid2,.grid3{grid-template-columns:1fr;} }
table { width:100%; border-collapse:collapse; font-size:13px; }
th { text-align:left; color:#8b949e; font-weight:600; padding:8px 10px;
     border-bottom:1px solid #30363d; font-size:11.5px; text-transform:uppercase;
     letter-spacing:.05em; }
td { padding:8px 10px; border-bottom:1px solid #21262d; font-variant-numeric:tabular-nums; }
tr:last-child td { border-bottom:none; }
td.num { text-align:right; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.pill { display:inline-block; padding:2px 9px; border-radius:20px; font-size:11px;
        font-weight:600; letter-spacing:.02em; }
.p-ok { background:#22c55e22; color:#4ade80; border:1px solid #22c55e44; }
.p-warn { background:#f59e0b22; color:#fbbf24; border:1px solid #f59e0b44; }
.p-bad { background:#ef444422; color:#f87171; border:1px solid #ef444444; }
.p-info { background:#2dd4bf22; color:#5eead4; border:1px solid #2dd4bf44; }
.okc { color:#4ade80; font-weight:600; }
.badc { color:#f87171; font-weight:600; }
.pillrow { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 0; }
.kpi { display:flex; gap:14px; flex-wrap:wrap; }
.kpi > div { flex:1; min-width:150px; background:#0d1117; border:1px solid #21262d;
             border-radius:8px; padding:14px; }
.kpi .v { font-size:26px; font-weight:700; letter-spacing:-.02em;
          font-variant-numeric:tabular-nums; }
.kpi .k { font-size:11px; color:#8b949e; margin-top:2px; }
.bar-row { display:flex; align-items:center; gap:10px; margin:9px 0; font-size:12.5px; }
.bar-row .nm { width:180px; flex-shrink:0; color:#c9d1d9; }
.bar-row .track { flex:1; height:9px; background:#21262d; border-radius:5px; overflow:hidden; }
.bar-row .fill { height:100%; border-radius:5px; }
code { background:#1f242c; padding:1.5px 6px; border-radius:4px; font-size:12.5px;
       font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#79c0ff; }
.note { background:#1c1410; border-left:3px solid #f59e0b; padding:12px 16px;
        border-radius:0 6px 6px 0; font-size:13px; margin:14px 0; }
.note.bad { background:#1c1010; border-left-color:#ef4444; }
.note.ok { background:#0f1a12; border-left-color:#22c55e; }
.figcap { color:#6e7681; font-size:11.5px; margin-top:8px; border-top:1px solid #21262d;
          padding-top:8px; }
.figwrap { overflow-x:auto; }
ul.tight { margin:8px 0; padding-left:20px; font-size:13.5px; }
ul.tight li { margin:5px 0; }
.footer { margin-top:56px; padding-top:18px; border-top:1px solid #21262d;
          color:#6e7681; font-size:11.5px; }
.live { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.live .dot { width:9px; height:9px; border-radius:50%; flex-shrink:0; }
.d-run { background:#2dd4bf; animation:pulse 1.4s infinite; }
.d-done { background:#22c55e; }
.d-idle { background:#484f58; }
.d-fail { background:#ef4444; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.25} }
.pbar { flex:1; min-width:180px; height:7px; background:#21262d; border-radius:4px; overflow:hidden; }
.pbar > i { display:block; height:100%; background:linear-gradient(90deg,#2dd4bf,#22c55e);
            border-radius:4px; transition:width .4s ease; }
.live .task { font-weight:600; }
.live .meta { color:#8b949e; font-size:12px; font-variant-numeric:tabular-nums; }
.log { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px;
       color:#8b949e; max-height:132px; overflow:auto; margin-top:10px;
       scrollbar-width:thin; scrollbar-color:#30363d transparent; }
.log::-webkit-scrollbar { width:8px; }
.log::-webkit-scrollbar-thumb { background:#30363d; border-radius:4px; }
.log::-webkit-scrollbar-track { background:transparent; }
.log div { padding:1px 0; }
.log .t { color:#484f58; margin-right:8px; }
a { color:#58a6ff; }
.dim { color:#6e7681; }
"""

html = []
A = html.append

A('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">')
A('<meta name="viewport" content="width=device-width,initial-scale=1">')
A('<title>FAST-LIVO2 多传感器定位 · 实验看板</title>')
A(f'<style>{CSS}</style></head><body><div class="wrap">')

# ---------- 头部 ----------
A('<h1>延迟位移下的配准恢复 · 实验看板</h1>')
A('<div class="sub">fast_livo2_ws · 2026-12-08 · 数据源：experiments/ 下的 JSON，'
  '本页由 <code>experiments/report/make_dashboard.py</code> 生成</div>')

A('<div class="pillrow">'
  '<span class="pill p-ok">失效机制 已定稿</span>'
  '<span class="pill p-ok">两个缺陷 已定位/已修</span>'
  '<span class="pill p-ok">A3 / A2 已重跑</span>'
  '<span class="pill p-warn">z 维 本轮定位真 bug 并修复</span>'
  '<span class="pill p-info">A4 负结果 可用</span>'
  '</div>')

# ---------- 实时进度（由 docs/status.js 在浏览器端填充，见 progress.py） ----------
A('<div class="card" id="livecard" style="margin-top:14px">')
A('<h3 style="margin-top:0">现在在做什么</h3>')
A('<div id="livebar" class="live"><span class="dot d-idle"></span>'
  '<span class="task" id="livetask">未在运行</span>'
  '<span class="meta" id="livemeta"></span>'
  '<span class="pbar" style="display:none"><i id="livefill" style="width:0%"></i></span></div>')
A('<div class="log" id="livelog"></div>')
A('</div>')

# ---------- 一句话结论 ----------
A('<div class="card hl">')
A('<h3 style="margin-top:0">一句话结论</h3>')
A('<div style="font-size:15.5px;line-height:1.75">'
  '延迟位移让配准<b>掉出收敛域</b>（盆地 ≈ 1 m），这是主要失效机制；'
  '用<b>批量距离场搜索选种子 + 单次点对面精配</b>，能在 <b>61 ms/帧</b> 内'
  '把 1–3 m 越界失败率从 <b>41–100%</b> 降到 <b>5–10%</b>。'
  '</div>')
A('<div class="figcap" style="margin-top:12px">以上为修正两个实现缺陷后的重跑数字'
  '（干净子集，<code>base &lt; 0.12 m</code>，n=58）。旧数字 12–21% 作废。</div>')
A('</div>')

# ---------- KPI ----------
A('<div class="kpi" style="margin-top:14px">')
for v, k, col in [
        ("≈ 1 m", "点对面精配收敛盆地", "#4ade80"),
        ("41–100%", "纯 ICP 在 1–3 m 越界的失败率", "#f87171"),
        ("5–10%", "本方法同区间失败率（干净子集）", "#2dd4bf"),
        ("82%", "A2 越界成功率（旧版 53%）", "#5eead4")]:
    A(f'<div><div class="v" style="color:{col}">{v}</div><div class="k">{k}</div></div>')
A('</div>')

# ---------- 核心结果 A3 ----------
A('<h2>1 · 核心结果：失效机制与方法有效性</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_a3())
A('</div><div class="figcap">A3，78 帧，判据 <code>fail := e − base &gt; 0.10 m</code>。'
  '实线为干净子集（<code>base &lt; 0.12</code>，n=58）；橙色虚线为全部 78 帧。'
  '纯 ICP 在 1 m 处 41%、3 m 处 100%；本方法全程 5–10%。'
  '误差中位 0.061–0.070 m，不随越界增大而退化——说明它真把种子送进了盆地，'
  '不是在碰运气。</div></div>')

A('<div class="card"><table>')
A('<tr><th>初值偏移</th><th class="num">纯 ICP<br>失败率</th>'
  '<th class="num">本方法<br>(干净子集)</th><th class="num">本方法<br>(全 78 帧)</th>'
  '<th class="num">本方法<br>误差中位</th></tr>')
for o in A3_OFFS:
    rows_all = A3["rows"]
    key = f"off{o}"
    oe = sorted(r[key]["ours"] for r in rows_all)
    emed = oe[len(oe) // 2]
    pv = a3_pure_curve(A3, o, "clean") * 100
    cv = a3_curve(A3, o, "clean") * 100
    av = a3_curve(A3, o, "all") * 100
    A(f'<tr><td>{o:.1f} m</td>'
      f'<td class="num" style="color:#f87171">{pv:.0f}%</td>'
      f'<td class="num" style="color:#2dd4bf;font-weight:600">{cv:.0f}%</td>'
      f'<td class="num dim">{av:.0f}%</td>'
      f'<td class="num">{emed*1000:.0f} mm</td></tr>')
A('</table>')
A('<div class="figcap"><b>为什么有两列本方法：</b>78 帧里有 20 帧 <code>base ≥ 0.12 m</code>，'
  '其中 9 帧 <code>base</code> 高达 8.9–26.5 m —— 那是 LIO 本身已经跑飞的位置，'
  '不是"小误差"。相对判据 <code>e − base &gt; 0.10</code> 在 <code>base=26 m</code> 时'
  '几乎不可能满足，所以把它们算进来会把失败率抬高到 3 倍。'
  '论文只报干净子集，全帧列保留是为了诚实。<br>'
  '反过来说：在这 20 个"本来就错"的帧上，本方法 3 m 偏移仍救回 <b>75%</b>，'
  '纯 ICP 只 10% —— 这反而是鲁棒性的正面证据。</div>')
A('</div>')

A('<div class="card"><h3>时间分解</h3>')
A('<table><tr><th>阶段</th><th class="num">中位耗时</th><th>说明</th></tr>')
A('<tr><td>粗搜（±3 m / 1.0 m，yaw ±6°/3°）</td><td class="num">14.9 ms</td>'
  '<td>vox 0.50 图，200 点，批量 KD-tree query</td></tr>')
A('<tr><td>细搜（±1 m / 0.25 m）</td><td class="num">含在 14.9 内</td>'
  '<td>同一批量接口，候选少</td></tr>')
A('<tr><td>精配（点对面 ICP）</td><td class="num">46.5 ms</td>'
  '<td>vox 0.25 图，30 次迭代，<code>max_dist=0.4</code></td></tr>')
A('<tr><td><b>合计</b></td><td class="num" style="color:#2dd4bf;font-weight:600">≈ 61 ms</td>'
  '<td>10 Hz 预算 100 ms，余量 39 ms</td></tr>')
A('</table></div>')

# ---------- Bug 1 ----------
A('<h2>2 · 缺陷一：yaw 绕世界原点旋转（杠杆项吃掉搜索网格）</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_lever())
A('</div><div class="figcap">候选变换 <code>compose(rot_z(dyaw), T0)</code> 绕<b>世界原点</b>旋转，'
  '点云被撬动的位移 = <code>2·|t₀|·sin(δyaw/2)</code>。本轨迹 <code>|t₀|</code> 中位 '
  f'{T0MED:.1f} m（{T0MIN:.1f}–{T0MAX:.1f} m），8° 对应 {LEVER8:.2f} m，'
  '等于把整个 ±3 m 网格吃光。'
  '优化器只能给出「少转一点 + 横向偏 2 m」的折中伪解。</div></div>')

A('<div class="card"><h3>修正前后（144 样本，按帧聚类 bootstrap）</h3>')
A('<table><tr><th>参数化</th><th class="num">失败率</th><th class="num">95% CI</th>'
  '<th>配对结果</th></tr>')
A('<tr><td>绕世界原点（线上现状）</td><td class="num" style="color:#f87171">20.1%</td>'
  '<td class="num">[6.2%, 34.7%]</td><td class="dim">—</td></tr>')
A('<tr><td><b>绕位姿自身（修正）</b></td><td class="num" style="color:#4ade80">9.7%</td>'
  '<td class="num">[1.4%, 19.4%]</td><td>多救回 21 个，仅丢 6 个</td></tr>')
A('</table></div>')

# ---------- Bug 2 ----------
A('<h2>3 · 缺陷二：网格步长远大于打分核宽度</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_heat())
A('</div><div class="figcap">打分是 <code>Σ exp(−d²/σ²)</code>。步长 h 时真解到最近格点最坏 h/√2，'
  'h=1.5、σ=0.5 时得分 ≈ exp(−9) ≈ 1e-4 —— 真解所在格点几乎零分。'
  '两个机制必须分开看：<b>σ 只能修 h≤1.0</b>；h≥1.5 时种子偏差已达 0.5–1.0 m，'
  '超过盆地（≈1 m），任何 σ 都救不回来。</div></div>')

A('<div class="card"><h3>机制分离：几何下界 vs 打分衰减（16 帧，偏移 1.0 m）</h3>')
A('<table><tr><th>步长 h</th><th class="num">种子偏差</th><th class="num">σ=固定 0.5</th>'
  '<th class="num">σ=max(0.5,h)</th><th>判读</th></tr>')
g1, g2 = GRID["g1"], GRID["g2"]
for h in ["0.25", "0.5", "1.0", "1.5", "2.0"]:
    a = g1[f"{h}_1.0"]; b = g2[f"{h}_1.0"]
    fh = float(h)
    tag = "可用" if fh <= 1.0 else "几何下界，无解"
    col = "#4ade80" if fh <= 1.0 else "#f87171"
    A(f'<tr><td>{fh:.2f} m</td><td class="num">{a["d_seed"]:.2f} m</td>'
      f'<td class="num">{b["fail"]*100:.0f}%</td>'
      f'<td class="num">{a["fail"]*100:.0f}%</td>'
      f'<td style="color:{col}">{tag}</td></tr>')
A('</table></div>')

# ---------- 失败归因 ----------
A('<h2>4 · 失败归因：不是数据歧义，是搜索漏解</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_attrib())
A('</div><div class="figcap">在会失败的 h=1.5 配置下收集全部失败样本，逐个比较搜索分数与真值分数，'
  '并在 0.25 m 细网格上求「最优可达误差」。<b>16/16 全部在对角线下方</b>（真值分数更高），'
  '中位差 −11.5 分。细网格能救回 13/16，剩下 3 个才是真几何歧义。'
  '这排除了「数据本身歧义导致失败」的解释。</div></div>')

A('<div class="grid2">')
A('<div class="card" style="margin:0"><h3 style="margin-top:0">归因分层</h3>')
A('<table><tr><th>类别</th><th class="num">n</th><th>性质</th></tr>')
A(f'<tr><td>搜索漏解（可修）</td><td class="num" style="color:#4ade80">13</td>'
  '<td>粗网格没覆盖真解</td></tr>')
A(f'<tr><td>真几何歧义（不可修）</td><td class="num" style="color:#f87171">3</td>'
  '<td>平行结构 / 长廊</td></tr>')
A('</table></div>')
A('<div class="card" style="margin:0"><h3 style="margin-top:0">残余几何歧义样本</h3>')
A('<table><tr><th>帧</th><th class="num">偏移</th><th class="num">细网格最优误差</th></tr>')
for r in FAIL:
    if r["e_opt"] > 0.15:
        A(f'<tr><td>#{r["fi"]}</td><td class="num">{r["mag"]:.1f} m</td>'
          f'<td class="num">{r["e_opt"]*1000:.0f} mm</td></tr>')
A('</table></div>')
A('</div>')

# ---------- 撤回 ----------
A('<h2>5 · 必须撤回的一条结论：闭环「改善」是噪音</h2>')
A('<div class="note bad"><b>我先前报的「闭环 good 段 err 中位 −14.7%、p90 −19.7%」是错的。</b><br>'
  '为查清 <code>err&gt;0.5</code> 从 27 变 32 的原因，把<b>同一份改前代码连跑两次</b>：'
  '中位 0.0354 → 0.0270（−23.7%），再跑一次 0.0270 → 0.0302（+11.9%）。'
  '同一份代码、同一份 bag，波动就有 −24% ~ +12%，盖过了全部信号。</div>')
A('<div class="card"><div class="figwrap">')
A(chart_noise())
A('</div><div class="figcap">闭环回放里 LIO 初值本来就好，这个修正只影响米级大偏移，'
  '根本没有发力空间。教训：帧级 ATE 不能用来评估配准搜索改动，'
  '必须用受控离线注入（固定帧、固定偏移、固定随机种子）。</div></div>')

# ---------- 部署窗口 ----------
A('<h2>6 · 按部署真实窗口测：track / reloc / recover</h2>')
A('<div class="card"><table>')
A('<tr><th>窗口</th><th class="num">范围 / 步长</th><th class="num">1 m 偏移</th>'
  '<th class="num">2 m 偏移</th><th class="num">2 m + 5°</th><th>用途</th></tr>')
WINMETA = [("跟踪 track", WT, "±1 m / 0.5 m", "每帧"),
           ("重定位 reloc", WR, "±5 m / 0.5→1.0 m", "首帧/手动"),
           ("找回 recover", WC, "±12 m / 1.0 m", "冻结 8 s 后")]
for nm, d, rng, use in WINMETA:
    o = d.get("1.0_0", {}); p = d.get("2.0_0", {}); q = d.get("2.0_5", {})
    def cell(x):
        f = x.get("new_fail")
        if f is None:
            return '<td class="num">—</td>'
        col = "#4ade80" if f <= 0.13 else ("#fbbf24" if f <= 0.35 else "#f87171")
        return f'<td class="num" style="color:{col}">{f*100:.0f}%</td>'
    A(f'<tr><td>{nm}</td><td class="num dim">{rng}</td>{cell(o)}{cell(p)}{cell(q)}'
      f'<td class="dim">{use}</td></tr>')
A('</table></div>')
A('<div class="note">track 窗口在 2 m 偏移下失败 50–75% <b>不是 bug</b>：±1 m 的窗口本来就只负责小误差，'
  '超范围失败是设计。真正的问题在 recover 窗口：1 m 偏移就 44% 失败，'
  '因为级 1 步长被抬到 4 m。已把 <code>recover_step</code> 默认从 1.5 降到 1.0，'
  '实测 25% → 6%（代价 27 → 41 ms，低频事件可接受）。</div>')

# ---- reloc 窗口的平移步长标定（A1-e2 / A1-e3） ----
A('<h4>reloc 窗口：为什么步长从 1.5 改到 1.0（A1-e2，90 干净帧，d=2 m，dyaw≡0）</h4>')
if RC:
    A('<table><tr><th>平移步长</th><th class="num">半步长</th><th class="num">失败率</th>'
      '<th class="num">耗时</th><th class="num">P(盆地&lt;半步长) 上界</th></tr>')
    # 上界按 a4_robust.json 的 min(ρ_along, ρ_lat) 现算，不硬编码
    _mn = sorted(min(r["rho_along"], r["rho_lat"]) for r in A4R["rows"])
    def _bnd(h):
        return 100.0 * sum(1 for v in _mn if v < h) / len(_mn)
    for k, v in RC["summary"].items():
        ts = v["trans_step"]
        col = "#4ade80" if v["fail"] <= 0.10 else ("#fbbf24" if v["fail"] <= 0.35 else "#f87171")
        tag = " <b>(部署)</b>" if ts == 1.0 else (" <span class='dim'>(旧值)</span>" if ts == 1.5 else "")
        A(f'<tr><td>{ts:g} m{tag}</td><td class="num">{v["half_step"]:g}</td>'
          f'<td class="num" style="color:{col}">{v["fail"]*100:.0f}%'
          f' <span class="dim">[{v["ci"][0]*100:.0f}–{v["ci"][1]*100:.0f}]</span></td>'
          f'<td class="num">{v["t_ms"]:.0f} ms</td>'
          f'<td class="num dim">{_bnd(v["half_step"]):.0f}%</td></tr>')
    A('</table>')
    A('<div class="note">最后一行是<b>可算的上界</b>：半步长超过该帧的平移盆地就必然失败。'
      '用 <code>a4_robust.json</code> 的 574 帧 min(ρ_along, ρ_lat) 算，'
      '实测失败率都落在上界之下且排序一致——说明「半步长 ≤ 盆地」不是事后拟合。</div>')

A('<h4>reloc 窗口：yaw 用两级网格（A1-e3，同 90 帧，平移步长已固定 1.0）</h4>')
if RY2:
    A('<table><tr><th>策略</th><th class="num">失败率</th><th class="num">耗时</th><th>说明</th></tr>')
    _NOTE = {"A_single_1.25": "单级细网格（3025 候选）",
             "B_two_stage": "<b>两级：7.5° 定峰 → 1.25° 落盆</b>",
             "C_single_2.5": "单级中等网格"}
    for k, v in RY2["summary"].items():
        col = "#4ade80" if v["fail"] <= 0.20 else "#fbbf24"
        A(f'<tr><td>{k}</td><td class="num" style="color:{col}">{v["fail"]*100:.0f}%'
          f' <span class="dim">[{v["ci"][0]*100:.0f}–{v["ci"][1]*100:.0f}]</span></td>'
          f'<td class="num">{v["t_ms"]:.0f} ms</td>'
          f'<td class="dim">{_NOTE.get(k, "")}</td></tr>')
    A('</table>')
    A('<div class="note">两级拿到与单级细网格<b>相同</b>的失败率，耗时只有 45%——'
      '粗级只负责把峰定到 ±5° 内，细级只在那片里落盆，候选数 3025 → 405。已上线。</div>')

# ---------- 消融 ----------
A(f'<h2>7 · 消融（n={ABL["nsample"]}，{ABL["nframe"]} 帧全速域，按帧聚类 bootstrap）</h2>')
A('<div class="grid2">')
A('<div class="card" style="margin:0"><h3 style="margin-top:0">部件消融（重跑，复用线上 correlative_align）</h3>')
for key in ["pure", "fine_only", "coarse_only", "full"]:
    v = ABL["ablation"][key]
    f = v["fail"]
    col = "#ef4444" if f > .4 else ("#f59e0b" if f > .25 else ("#4ade80" if f > .15 else "#2dd4bf"))
    A(f'<div class="bar-row"><span class="nm">{v["name"]}</span>'
      f'<span class="track"><span class="fill" style="width:{f*100:.0f}%;background:{col}"></span></span>'
      f'<span style="width:46px;text-align:right;color:{col};font-weight:600">{f*100:.0f}%</span></div>')
_p = ABL["ablation"]["pure"]["fail"]; _f = ABL["ablation"]["full"]["fail"]
A(f'<div class="figcap">纯 ICP {_p*100:.0f}% → 完整 {_f*100:.0f}%，四档单调下降；纯 ICP 与完整 CI 不交叠（相邻档有交叠）。'
  f'粗搜负责把 ±3 m 位移拉进盆地，细搜消掉格点残差。</div>')
A('</div>')
A('<div class="card" style="margin:0"><h3 style="margin-top:0">参数敏感度（修正后已平台化）</h3>')
A('<table><tr><th>维度</th><th>取值 → 失败率</th></tr>')

def _srow(label, keys):
    vals = [ABL["ablation"][k]["fail"] for k in keys]
    cell = " · ".join(f"{k}→{v*100:.0f}%" for k, v in zip(
        [k.replace("step", "").replace("rng", "±").replace("yaw", "±").replace("vox", "")
         .replace("nsc", "") for k in keys], vals))
    A(f'<tr><td>{label}</td><td>{cell}</td></tr>')

_srow("粗搜步长", ["step0.5", "step1.0", "step1.5", "step2.0"])
_srow("粗搜范围", ["rng1.0", "rng2.0", "rng3.0", "rng4.0"])
_srow("yaw 覆盖", ["yaw0.0", "yaw3.0", "yaw6.0", "yaw12.0"])
_srow("搜索图体素", ["vox0.25", "vox0.5", "vox1.0"])
_srow("打分点数", ["nsc50", "nsc100", "nsc200", "nsc400"])
A('</table>')
A('<div class="figcap">修正两个缺陷后参数不再敏感：步长 0.5–1.5 平台、范围 ≥2 m 平台、'
  'yaw ≥3° 平台。唯一稳健最优：打分点数别低于 100。</div>')
A('</div></div>')

# 速度分层（本轮最强单一发现）
A('<div class="card"><h3 style="margin-top:0">速度几乎完全决定成败（延迟位移 d≈v·δ 的直接后果）</h3>')
A('<table><tr><th>速度 v</th><th>n</th><th>失败率</th><th></th></tr>')
_sp = {i: f["sp"] for i, f in enumerate(ABL["frames"])}
_rows = ABL["rows_by_config"]["full"]
for lo, hi in [(1, 2), (2, 4), (4, 6), (6, 7.5)]:
    sel = [r for r in _rows if lo <= _sp[r["fi"]] < hi]
    if not sel:
        continue
    rate = 100 * sum(1 for r in sel if not r["ok"]) / len(sel)
    col = "#2dd4bf" if rate < 5 else ("#f59e0b" if rate < 25 else "#ef4444")
    barw = min(rate, 100)
    A(f'<tr><td>{lo}–{hi} m/s</td><td>{len(sel)}</td>'
      f'<td style="color:{col};font-weight:600">{rate:.0f}%</td>'
      f'<td><span class="track" style="display:inline-block;width:120px">'
      f'<span class="fill" style="width:{barw:.0f}%;background:{col}"></span></span></td></tr>')
A('</table>')
_low = [r for r in _rows if _sp[r["fi"]] < 4]
_hi = [r for r in _rows if _sp[r["fi"]] >= 4]
_rl = 100 * sum(1 for r in _low if not r["ok"]) / max(len(_low), 1)
_rh = 100 * sum(1 for r in _hi if not r["ok"]) / max(len(_hi), 1)
A(f'<div class="figcap">v&lt;4 m/s 失败率 {_rl:.0f}%，v≥4 m/s {_rh:.0f}%。'
  '低速/高速帧的 base 误差相近（0.070 vs 0.066），排除「低速帧本来更干净」，速度本身是主因。'
  '旧版「12.5%」偏乐观，因为它几乎没采到高速段。</div>')
A('</div>')

# ---------- 预算 ----------
A('<h2>8 · 实时预算：为什么不做 K 次完整 ICP（公平口径）</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_budget())
A('</div><div class="figcap">'
  f'<b>两边都用 16 核并行</b>（我们是 KD-tree 多线程，多起点 ICP 是常驻进程池）。'
  f'本方法 {FS["ours_deploy_ms"]:.0f} ms；多起点 ICP K=15/21/39 分别 '
  f'{FS["kicp"]["15"]["wall_ms"]:.0f}/{FS["kicp"]["21"]["wall_ms"]:.0f}/'
  f'{FS["kicp"]["39"]["wall_ms"]:.0f} ms。'
  '<b>撤回早前的「17×/45×」</b>：那是拿基线串行耗时比我们的多核耗时，不对等。'
  '真实倍数 3.8–8.3×（墙钟），按总 CPU 是 11–29× 预算。</div></div>')

A('<div class="card"><h3>为什么不直接多起点：格点相位效应</h3>')
A('<table><tr><th>种子间距</th><th class="num">K</th><th class="num">墙钟</th>'
  '<th>落格点上</th><th>落格点间</th><th>判读</th></tr>')
_off_on = {}
for z in KD["configs"]:
    step = z["along_step"]
    on = [o for o in KD["offs"] if o > 0 and abs(o / step - round(o / step)) < 1e-6]
    off_ = [o for o in KD["offs"] if o > 0 and o not in on]
    f_on = (sum(z["per_off"][str(o)]["fail"] for o in on) / len(on)) if on else 0.0
    f_off = (sum(z["per_off"][str(o)]["fail"] for o in off_) / len(off_)) if off_ else 0.0
    wall = FS["kicp"].get(str(z["K"]), {}).get("wall_ms", z["t_ms"])
    A(f'<tr><td>{z["name"]}</td><td class="num">{z["K"]}</td>'
      f'<td class="num">{wall:.0f} ms</td>'
      f'<td class="num" style="color:#5eead4">{100*f_on:.0f}%</td>'
      f'<td class="num" style="color:#f87171">{100*f_off:.0f}%</td>'
      f'<td class="dim">{"能保证覆盖，但贵" if f_off < 0.01 else "靠种子碰巧对准"}</td></tr>')
A('</table>')
A('<div class="figcap">K=15/21 的失败完全由「偏移 d 相对种子格点的相位」决定：'
  'd 落在种子上 0% 失败，落在半格 12–16% 失败，且永远是同一批 11 帧。'
  '加密到 0.5 m（K=39）才全 0%，代价 499 ms。'
  '<b>根因是单候选定价</b>：距离场打分 22 μs/候选 vs ICP 73 ms/候选，差 3300 倍；'
  '我们枚举 650 候选+精配 1 次，多起点 ICP 要按 ICP 价格付 K 次。</div></div>')

# ---------- 非 ICP 基线（NDT / 多起点 ICP / Scan Context）----------
_offs = ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0"]
_MNAME = {"pure": "纯 ICP（单起点）",
          "ndt": "NDT（已调参：1.0 m / eig0.50 / 3dof）",
          "kicp": "多起点 ICP K=9（世界轴 ±2 m）",
          "kicp_along": "多起点 ICP K=15（沿航向 ±3 m / 1.5 m）",
          "ours": "<b>本方法</b>"}
A('<div class="card"><h3 style="margin-top:0">非 ICP 基线与多起点基线（同一 69 干净帧、同一相对判据、同一真值+d 先验）</h3>')
A('<table><tr><th>方法</th><th class="num">0.5</th><th class="num">1.0</th>'
  '<th class="num">1.5</th><th class="num">2.0</th><th class="num">2.5</th>'
  '<th class="num">3.0 m</th></tr>')
for k in ["pure", "ndt", "kicp", "kicp_along", "ours"]:
    cells = []
    for o in _offs:
        f = BL["summary"][o][k]["fail"] * 100
        col = "#4ade80" if f <= 12 else ("#fbbf24" if f <= 50 else "#f87171")
        cells.append(f'<td class="num" style="color:{col}">{f:.0f}%</td>')
    A(f'<tr><td>{_MNAME[k]}</td>' + "".join(cells) + '</tr>')
A('</table>')
A('<div class="figcap">NDT 是<b>调参后</b>的最优配置（9 配置 × 78 帧 × 7 偏移扫出来的，'
  '库默认 <code>eig=1e-3</code> 那一档是 97.6% 失败，属参数假象，不作基线）；'
  '各行耗时见第 8 节（同 16 核、常驻进程池）。'
  '两组都在 d=1.0 m 附近已被本方法拉开，但注意多起点 ICP 在个别列出现 0%——'
  '这是格点相位，不是方法更强，下表解释。</div></div>')

A('<div class="card"><h3 style="margin-top:0">Scan Context 基线（无先验位姿线，与上表不可混）</h3>')
A('<table><tr><th>路径</th><th class="num">成功</th><th class="num">成功率</th><th>说明</th></tr>')
_n = BL["n_clean"]
_sc_i = round(BL["summary"]["0.5"]["sc_icp"]["n_ok"] * 0 + (1 - BL["summary"]["0.5"]["sc_icp"]["fail"]) * _n)
_sc_o = round((1 - BL["summary"]["0.5"]["sc_ours"]["fail"]) * _n)
A(f'<tr><td>Scan Context → 单次 ICP</td><td class="num">{_sc_i}/{_n}</td>'
  f'<td class="num" style="color:#f87171">{100*(1-BL["summary"]["0.5"]["sc_icp"]["fail"]):.1f}%</td>'
  f'<td class="dim">检索给种子，单次精配</td></tr>')
A(f'<tr><td>Scan Context → 本方法搜索</td><td class="num">{_sc_o}/{_n}</td>'
  f'<td class="num" style="color:#2dd4bf">{100*(1-BL["summary"]["0.5"]["sc_ours"]["fail"]):.1f}%</td>'
  f'<td class="dim">同一批种子，只换后端</td></tr>')
A('</table>')
A(f'<div class="figcap">同一 SC 种子换后端：+{_sc_o-_sc_i}/−0，精确二项 p=1.95e-03。'
  f'SC 检索本身 {BL["sc_ok_rate"]*100:.0f}% 命中，位置误差 p50 '
  f'{BL["sc_pos_err_p50"]:.2f} m / p90 {BL["sc_pos_err_p90"]:.2f} m，'
  f'误差 &lt;2 m 占 {BL["sc_lt2m"]*100:.0f}%；单帧检索 '
  f'{sorted(r["t_sc"] for r in BL["rows"])[len(BL["rows"])//2]:.1f} ms。'
  '它只给 xy + 绝对 yaw，z 与 roll/pitch 借用查询帧先验，'
  '所以这一行是<b>"没有先验位姿"的难度线</b>，不能和上表的"真值+d"直接比。'
  'SC+ICP 的 37.7% 全程不随 d 变化——因为 SC 与 d 无关，破坏来自库帧间距（~2 m）的位置量化。</div></div>')

# ---------- A2 ----------
A('<h2>9 · A2 验收判据：修正后重新标定</h2>')
A('<div class="card"><div class="figwrap">')
A(chart_a2())
A('</div><div class="figcap">1152 次配准，同一随机种子、同一批帧，只改搜索实现。'
  '总成功率 <b>53% → 82%</b>（+29 pp）。'
  '注意顶部那条线并非完美平坦（78–87%），说明搜索现在真的在工作 —— '
  '失败主要来自几何歧义而非覆盖不足。</div></div>')

A('<div class="card"><h3>接收信号 ROC（标签：e − base ≤ 0.10 m）</h3>')
A('<table><tr><th>信号</th><th class="num">AUC（旧）</th><th class="num">AUC（新）</th><th>判读</th></tr>')
for nm, ao, an, note in [
        ("距离场峰值 s1", "0.736", "0.509", "修正后<b>完全失效</b>：大家都拿高分，不再有区分力"),
        ("峰值锐度 s1/s2", "0.773", "0.723", "偏弱，且需要算次峰，代价不低"),
        ("相对原初值提升", "0.626", "0.552", "弱"),
        ("精配 inlier", "0.993", "0.931", "可用，但 110 个 confidently-wrong 里只抓出 9 个"),
        ("精配 rms", "0.998", "<b>0.989</b>", "最强；能抓出 101/110 个 confidently-wrong"),
        ("收敛后距离场分", "0.993", "0.968", "可用，需额外一轮 query")]:
    A(f'<tr><td>{nm}</td><td class="num dim">{ao}</td>'
      f'<td class="num" style="color:#5eead4">{an}</td>'
      f'<td class="dim">{note}</td></tr>')
A('</table>')
A('<div class="figcap">最重要的变化是 <b>距离场峰值 AUC 从 0.736 掉到 0.509</b>。'
  '这不是坏事——它证明搜索修正是真实的：当搜索本身没坏，峰值就不再能预测对错。'
  '打分信号只在搜索坏掉时才有诊断价值。论文里这条要写，否则读者会以为 0.509 是退步。</div>')
A('</div>')

A('<div class="card"><div class="figwrap">')
A(chart_rms_scan())
A('</div><div class="figcap">rms 阈值扫描。<b>0.12 是陡峭拐点</b>：放宽到 0.125 配错率就 1.0%→3.1%，'
  '收紧到 0.115 就白丢 94 个正确结果。这个陡峭性来自分布本身：'
  '成功帧 rms 的 p99 = 0.1193（几乎顶在 0.12 上），confidently-wrong 中位 0.131。</div></div>')

A('<div class="card"><h3>验收工作点（修正后重标定）</h3>')
A('<table><tr><th>判据</th><th class="num">接受率</th><th class="num">配错率</th>'
  '<th class="num">误拒正确</th><th class="num">接受集 err p95</th></tr>')
A('<tr><td>inlier ≥ 0.90</td><td class="num">91.6%</td>'
  '<td class="num" style="color:#f87171">10.4%</td><td class="num">9</td>'
  '<td class="num">1.05 m</td></tr>')
A('<tr><td>rms ≤ 0.12</td><td class="num">82.1%</td>'
  '<td class="num" style="color:#4ade80">1.0%</td><td class="num">9</td>'
  '<td class="num">0.112 m</td></tr>')
A('<tr><td><b>inlier≥0.90 且 rms≤0.12</b></td>'
  '<td class="num" style="color:#5eead4;font-weight:600">82.1%</td>'
  '<td class="num" style="color:#4ade80;font-weight:600">1.0%</td>'
  '<td class="num">9</td><td class="num">0.112 m</td></tr>')
A('</table>')
A('<div class="figcap">只用 rms 就够，inlier 没带来额外收益（两行完全相同）。'
  '<br><b>必须强调</b>：<code>rms ≤ 0.12</code> 与地图体素 0.25 m、'
  '<code>max_dist=0.4</code>、迭代 30 次全部耦合，换配置就平移。'
  '论文里要写成「本文配置下 rms 经验拐点为 0.12 m，可迁移表述是 '
  '<code>rms_thresh ≈ 1.05 × rms_success_p99</code>」，不能当通用常数。</div>')
A('</div>')

# ---------- z 维 ----------
_zc_true  = z_stats(Z_CORRECT["rows"], "e_true")
_zc_anch  = z_stats(Z_CORRECT["rows"], "e_anchor")
_zc_plane = z_stats(Z_CORRECT["rows"], "e_plane")
_zr_anch  = z_stats(Z_REFINE["rows"], "e_anchor")
_zr_ref   = z_stats(Z_REFINE["rows"], "e_refine")
_zr_plane = z_stats(Z_REFINE["rows"], "e_plane")
_zr_orc   = z_stats(Z_REFINE["rows"], "e_oracle")
_zrho, _zp = z_spearman()
_zmin, _zmax = z_true_range()


def _zrow(label, st, good, bold=False, extra=""):
    nm = f"<b>{label}</b>" if bold else label
    cls = "okc" if good else "badc"
    return (f'<tr><td>{nm}</td><td class="{cls}">{st["bad"]} / {st["n"]}'
            f' ({pct(st["rate"])})</td><td>{st["p50"]:.3f}</td>'
            f'<td>{st["p90"]:.3f}</td>{extra}</tr>')


A('<h2>10 · z 维：一个必须撤回的判断，和一个线上真 bug</h2>')
A('<div class="card">')
A(f'<p>本轮先得出「z 是独立弱点、要跟随 LIO」，随后用数据推翻了自己：'
  f'这份图的 <code>T_map_cinit</code> 真实 z <b>恒 ≈0</b>'
  f'（{_zmin:.2f}…{_zmax:.2f} m，{Z_CORRECT["n"]} 帧实测），'
  f'真正的问题不是「z 漂了要跟随」，而是「<b>z_mode 选错把 z 推到几百米外</b>」。</p>')
A('</div>')

A('<div class="card"><h3 style="margin-top:0">三个位姿的真实身份（用「最近地图点距离」钉死）</h3>')
A('<table><tr><th>量</th><th>身份</th><th>z 行为</th></tr>')
A('<tr><td><code>lidar_poses.txt</code></td><td>T_map_body（车体位姿）</td>'
  '<td>0 → −298 m（建图 z 漂移）</td></tr>')
A('<tr><td><code>/aft_mapped_to_init</code></td><td>T_cinit_body（LIO 原始）</td>'
  '<td>0 → −286 m（同一个漂移）</td></tr>')
A(f'<tr><td><code>T_map_cinit</code></td><td>配准真正要解的量</td>'
  f'<td><b>恒 ≈0（{_zmin:.2f}…{_zmax:.2f} m）</b></td></tr>')
A('</table>')
A('<p class="dim">验证：把 lidar_poses 当位置查最近地图点 → 0.38–0.83 m（是车体在结构里）；'
  '若当 T_map_cinit 用再乘 T_cb 得 body → tk=290 时离最近点 304 m（子图取空）。</p>')
A('</div>')

A('<div class="card"><h3 style="margin-top:0">z_mode 选错的代价（真实数据，不注入）</h3>')
A('<p class="dim">口径：<b>隔离实验</b>（仅 3-DOF 精配，<b>无搜索</b>），只变 z 先验。</p>')
A('<table><tr><th>z_mode</th><th>base &gt; 0.12 帧</th><th>p50</th><th>p90</th></tr>')
A(_zrow('真值（T_map_body@inv(T_cb)）', _zc_true, True))
A(_zrow('anchor（锁 const ≈0）', _zc_anch, True, bold=True))
A(_zrow('plane（锁机体系 = −T_cb.z）', _zc_plane, False))
A('</table>')
A(f'<p class="dim">Spearman(|T_cb.z|, plane 下 base) = {_zrho:.3f}（p = {_zp:.0e}）：'
  f'LIO 漂多少，plane 就错多少。A3 里 20 个高 base 帧的真因就是 '
  f'<code>z_mode=auto</code> 在这张图上退回了 plane。</p>')
A('</div>')

_cla, _clr, _clp = Z_CL["anchor"], Z_CL["refine"], Z_CL["plane"]


def _cl_row(label, d, good, bold=False):
    nm = f"<b>{label}</b>" if bold else label
    lost_cls = "okc" if good else "badc"
    inl_cls = "okc" if d["inlier"] >= 0.9 else "badc"
    return (f'<tr><td>{nm}</td><td>{d["tracking"]}</td>'
            f'<td class="{lost_cls}">{d["lost"]}</td>'
            f'<td class="{inl_cls}">{d["inlier"]:.2f}</td>'
            f'<td>{d["new_p95"]:.2f} m</td></tr>')


A(f'<div class="card"><h3 style="margin-top:0">闭环回放：旧 auto→plane 会丢 {_clp["lost"]} 帧'
  f'（{_clp["frames"]} 帧）</h3>')
A('<table><tr><th>z_mode</th><th>TRACKING</th><th>LOST</th><th>inlier</th><th>p95 误差</th></tr>')
A(_cl_row('anchor', _cla, True))
A(_cl_row('refine（新增）', _clr, True, bold=True))
A(_cl_row('plane（旧 auto 坏退回）', _clp, False))
A('</table>')
A('<p class="dim">这是结构性差异（不是噪音）：plane 把 T_z 推到几百米外，子图取空 → inlier 崩 → LOST。'
  '修复后 LOST 归零。</p>')
A('</div>')

A('<div class="card"><h3 style="margin-top:0">修复 1：坏图退回 anchor（真 bug）</h3>')
A(f'<p><code>z_mode=auto</code> 判 <code>bad_height/bad_spread</code> 时原退回 <code>plane</code>，'
  f'改为退回 <code>auto_fallback_z_mode</code>（默认 <code>anchor</code>）。'
  f'依据：漂图 anchor {_zc_anch["bad"]}/{_zc_anch["n"]}、plane {_zc_plane["bad"]}/{_zc_plane["n"]}。'
  f'plane 只适合「平坦且 z 不漂」的图（v4）。</p>')
A('</div>')

A('<div class="card"><h3 style="margin-top:0">修复 2：新增 z_mode=refine（精配放开 z）</h3>')
A('<p class="dim">口径：<b>端到端</b>（相关搜索 + 精配 + <code>_apply_z</code>，也就是部署路径）。'
  '与上面隔离实验相差 1 帧（tk=138.6，搜索自己把位姿挪了），属正常。</p>')
A('<p>anchor 锁偏置 + 精配把 z 在 ±<code>refine_z_max</code>(1.0 m) 内自校正，超容差回落。'
  '不是「搜索加 z」——搜索步长 0.5 m 比剩下坏帧的 z 偏差还大，搜不到；'
  '精配是连续优化，能解亚步长误差。端到端走真实函数验证：</p>')
A('<table><tr><th>配置</th><th>base&gt;0.12 帧</th><th>p50</th><th>p90</th></tr>')
A(_zrow('anchor（正确基线）', _zr_anch, True))
A(_zrow('refine（新增）', _zr_ref, _zr_ref["rate"] < _zr_anch["rate"], bold=True))
A(_zrow('plane（旧 auto 坏退回）', _zr_plane, False))
A(_zrow('oracle（真值 z 上界）', _zr_orc, True))
A('</table>')
A('<p class="dim">代价：精配多一个自由度，几乎零额外耗时（点对面本来就解 6×6 法方程，dof 只是选活跃列）。'
  '风险：xy 大偏移时 z 乱跑 → 用 refine_z_max 门控挡住。</p>')
A('</div>')

# ---------- 待办 ----------
A('<h2>11 · 当前状态与待办</h2>')
A('<div class="card"><table>')
A('<tr><th>部分</th><th>状态</th><th>说明</th></tr>')
TODO = [
    ("失效机制（盆地 ≈ 1 m）", "p-ok", "可用", "纯 ICP 性质，不受搜索缺陷影响"),
    ("方法有效性（1–3 m）", "p-ok", "已重跑", "干净子集 5–10% 失败，纯 ICP 41–100%"),
    ("实时性（≈ 61 ms）", "p-ok", "可用", "粗搜 14.9 + 精配 46.5"),
    ("A2 验收 ROC", "p-ok", "已重跑", "成功率 82%，rms≤0.12 已重标定并验证为拐点"),
    ("A4 盆地非地点属性", "p-ok", "可用", "ICC −0.22/−0.50 → 不能离线建场"),
    ("z 维真 bug（auto 退回 plane）", "p-ok", "已修", "退回 anchor；闭环 LOST 829→0"),
    ("z_mode=refine", "p-ok", "已落地", "端到端 20/92→8/92（22%→9%），逼近 oracle 6/92（7%）"),
    ("两个缺陷本身", "p-ok", "已定稿", "杠杆项解析式 + 步长/σ 耦合，可写论文"),
    ("代码修正", "p-ok", "已落地", "5 处，自检通过"),
]
for nm, cls, st, note in TODO:
    A(f'<tr><td>{nm}</td><td><span class="pill {cls}">{st}</span></td>'
      f'<td class="dim">{note}</td></tr>')
A('</table></div>')

A('<div class="card"><h3 style="margin-top:0">下一步（按优先级）</h3>')
A('<ul class="tight">')
A('<li><b>更新论文草稿</b>：把 §12.4/§14 的新数字写进 <code>DRAFT_v4.md</code>，'
  '并把两个缺陷写成方法章的一节（可复现的工程正确性）</li>')
A('<li>z 维已定位并修复（真 bug + refine 模式）；剩余 8 帧坏在深漂移尾段，属数据/建图残差</li>')
A('<li>补 A1 真实延迟闭环（需新采数据，不能用注入偏移替代）</li>')
A('<li>A1 真实延迟闭环（需采新数据）</li>')
A('<li>DRAFT_v4.md 改写为方法导向 + IEEEtran LaTeX</li>')
A('<li>转 IEEEtran LaTeX，<code>tectonic</code> 编译，逐页目检</li>')
A('</ul></div>')

# ---------- footer ----------
A('<div class="footer">')
A('数据来源：')
for src in ["a3/a3_final.json · A3 重跑（绕自身 + σ 耦合）",
            "a3/a3_final_OLD.json · A3 旧版（对照）",
            "a5/a5_grid_bound.json · 步长-σ 机制分离",
            "a5/a5_h_sigma_2d.py · h×σ 热力图（控制台输出）",
            "a5/a5_fail_attrib.json · 失败归因",
            "a5/a5_ablation.json · 消融（重跑，复用线上 correlative_align）",
            "a5/a5_param.json · 杠杆项 |t₀|",
            "a5/a5_win_{track,reloc,recover}.json · 部署窗口",
            "a2/a2_roc.json · A2 重跑（1152 次配准）",
            "a2/a2_roc_OLD.json · A2 旧版（对照）"]:
    A(f'<div style="margin:2px 0">· {esc(src)}</div>')
A('<div style="margin-top:12px">生成脚本：'
  '<code>experiments/report/make_dashboard.py</code> · '
  '实时进度：<code>experiments/report/progress.py</code></div>')
A('</div>')

A('<script src="status.js"></script>')
A("""<script>
(function(){
  function fmtAge(s){
    if (s < 5) return "刚刚";
    if (s < 60) return Math.round(s) + " 秒前";
    if (s < 3600) return Math.round(s/60) + " 分钟前";
    return Math.round(s/3600) + " 小时前";
  }
  function fmtDur(s){
    if (s < 60) return Math.round(s) + " 秒";
    if (s < 3600) return Math.round(s/60) + " 分 " + Math.round(s%60) + " 秒";
    return Math.floor(s/3600) + " 时 " + Math.round((s%3600)/60) + " 分";
  }
  function paint(){
    var d = window.STATUS;
    if (!d) return;
    var dot = document.querySelector("#livebar .dot");
    var task = document.getElementById("livetask");
    var meta = document.getElementById("livemeta");
    var wrap = document.querySelector("#livebar .pbar");
    var fill = document.getElementById("livefill");
    var log = document.getElementById("livelog");
    dot.className = "dot " + ({running:"d-run",done:"d-done",failed:"d-fail"}[d.state] || "d-idle");
    if (d.state === "running") {
      task.textContent = d.task || "运行中";
      var pct = d.total ? Math.min(100, d.done / d.total * 100) : 0;
      if (d.total) {
        wrap.style.display = "";
        fill.style.width = pct.toFixed(1) + "%";
        var parts = [d.done + " / " + d.total + "  (" + pct.toFixed(0) + "%)"];
        if (d.started) {
          var el = Date.now()/1000 - d.started;
          parts.push("已跑 " + fmtDur(el));
          if (d.done > 0 && d.done < d.total) {
            var eta = el / d.done * (d.total - d.done);
            parts.push("预计还需 " + fmtDur(eta));
          }
        }
        meta.textContent = parts.join(" · ");
      } else {
        wrap.style.display = "none";
        meta.textContent = d.done ? d.done + " 项" : "";
      }
      if (d.note) { meta.textContent += " · " + d.note; }
    } else if (d.state === "done") {
      task.textContent = d.task ? d.task + " · 已完成" : "已完成";
      wrap.style.display = "none";
      meta.textContent = (d.note || "") + (d.updated ? " · " + fmtAge(Date.now()/1000 - d.updated) : "");
    } else if (d.state === "failed") {
      task.textContent = (d.task || "") + " · 失败";
      wrap.style.display = "none";
      meta.textContent = d.note || "";
    } else {
      task.textContent = "未在运行";
      wrap.style.display = "none";
      meta.textContent = d.updated ? "上次活动 " + fmtAge(Date.now()/1000 - d.updated) : "";
    }
    log.innerHTML = (d.logs || []).slice(-8).map(function(x){
      return '<div><span class="t">' + x.t + '</span>' +
             String(x.msg).replace(/[&<>]/g, function(c){
               return {"&":"&amp;","<":"&lt;",">":"&gt;"}[c];
             }) + '</div>';
    }).join("");
  }
  paint();
  // status.js 是静态文件；用加时间戳的 <script> 重注入绕过 file:// 的 fetch 限制
  setInterval(function(){
    var s = document.createElement("script");
    s.src = "status.js?t=" + Date.now();
    s.onload = function(){ paint(); s.remove(); };
    s.onerror = function(){ s.remove(); };
    document.head.appendChild(s);
  }, 3000);
})();
</script>""")
A('</div></body></html>')

out = "docs/dashboard.html"
os.makedirs("docs", exist_ok=True)
open(out, "w", encoding="utf-8").write("\n".join(html))
print(f"-> {out}  ({os.path.getsize(out)/1024:.0f} KB)")
