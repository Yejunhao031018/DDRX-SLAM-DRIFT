#!/usr/bin/env python3
"""生成方法篇（DRAFT_v5）的 5 张图，全部从 JSON 读数，不手抄。

  fig1_recovery   恢复曲线：纯 ICP vs 本方法（69 干净帧，A3 新度量）
  fig2_basin      盆地分布 ECDF（along/lat，A4 574 帧）
  fig3_speed      失败率 vs 速度（A5 消融 full 配置，100 样本）
  fig4_accept     验收：rms / inlier 的成功-失败分布 + ROC（A2 1152 样本）
  fig5_z          z 模式对照 + 闭环 LOST（A5 z 实验）

输出到 docs/paper/fig_method/。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/paper/fig_method"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
})
C_ICP, C_OUR, C_OK, C_BAD = "#9aa0a6", "#2563eb", "#10b981", "#ef4444"


def _save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("->", p)


# ---------------------------------------------------------------- 1. recovery
def fig_recovery():
    d = json.load(open("experiments/a3/a3_final_newmetric.json"))["rows"]
    clean = [r for r in d if r["base"] < 0.12]
    offs = ["0.0", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0"]
    x = np.array([float(o) for o in offs])
    pure = [100 * np.mean([(r["off" + o]["pure"] - r["base"]) > 0.10 for r in clean]) for o in offs]
    ours = [100 * np.mean([(r["off" + o]["ours"] - r["base"]) > 0.10 for r in clean]) for o in offs]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(x, pure, "o-", color=C_ICP, lw=2, ms=5, label="pure ICP")
    ax.plot(x, ours, "s-", color=C_OUR, lw=2, ms=5, label="this method")
    ax.fill_between(x, ours, pure, color=C_OUR, alpha=0.10)
    ax.axhline(10, color=C_BAD, ls=":", lw=1)
    ax.annotate("10%", (0.05, 12), color=C_BAD, fontsize=7)
    ax.set_xlabel("injected offset $d$ (m)")
    ax.set_ylabel("failure rate (%)")
    ax.set_ylim(-3, 105)
    ax.set_xlim(-0.05, 3.05)
    ax.legend(frameon=False, loc="center right")
    ax.set_title("Recovery from out-of-basin offset\n(69 clean frames, no delay)", fontsize=8.5)
    _save(fig, "fig1_recovery.png")


# ---------------------------------------------------------------- 2. basin ECDF
def fig_basin():
    d = json.load(open("experiments/a4/a4_robust.json"))
    rows = d["rows"]
    al = np.sort([r["rho_along"] for r in rows])
    la = np.sort([r["rho_lat"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for v, c, lb in [(al, "#2563eb", "along-track"), (la, "#f59e0b", "lateral")]:
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.8, label=lb)
    ax.axhline(0.5, color="#9aa0a6", ls=":", lw=1)
    ax.axvline(1.0, color="#9aa0a6", ls=":", lw=1)
    ax.set_xlabel("per-frame 50%-recovery radius $\\rho$ (m)")
    ax.set_ylabel("cumulative fraction")
    ax.set_xlim(0, 2.6)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("The basin is a distribution, not a constant\n(574 frames)", fontsize=8.5)
    _save(fig, "fig2_basin.png")


# ---------------------------------------------------------------- 3. speed
def fig_speed():
    d = json.load(open("experiments/a5/a5_ablation.json"))
    sp = {i: f["sp"] for i, f in enumerate(d["frames"])}
    rows = d["rows_by_config"]["full"]
    bands = [(1, 2), (2, 4), (4, 6), (6, 7.5)]
    labs, vals, ns = [], [], []
    for lo, hi in bands:
        sel = [r for r in rows if lo <= sp[r["fi"]] < hi]
        if not sel:
            continue
        labs.append(f"{lo}–{hi}")
        vals.append(100 * np.mean([not r["ok"] for r in sel]))
        ns.append(len(sel))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    cols = [C_OK if v < 5 else (C_BAD if v > 20 else "#f59e0b") for v in vals]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, (b, v, n) in enumerate(zip(bars, vals, ns)):
        ax.text(i, v + 1.5, f"{v:.0f}%\nn={n}", ha="center", fontsize=7)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels([f"{l}" for l in labs])
    ax.set_xlabel("vehicle speed (m/s)")
    ax.set_ylabel("failure rate (%)")
    ax.set_ylim(0, 45)
    ax.set_title("Failure is set by speed, not offset\n($d\\approx v\\delta$), 100 samples", fontsize=8.5)
    _save(fig, "fig3_speed.png")


# ---------------------------------------------------------------- 4. acceptance
def fig_accept():
    rows = json.load(open("experiments/a2/a2_roc.json"))
    ok = [r for r in rows if r["ok_rel"]]
    bad = [r for r in rows if not r["ok_rel"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    # (a) rms histograms
    bins = np.linspace(0, 0.25, 40)
    ax1.hist([r["rms"] for r in ok], bins=bins, color=C_OK, alpha=0.7, label="correct", density=True)
    ax1.hist([r["rms"] for r in bad], bins=bins, color=C_BAD, alpha=0.7, label="wrong", density=True)
    ax1.axvline(0.12, color="k", ls="--", lw=1.2)
    ax1.text(0.125, ax1.get_ylim()[1] * 0.9, "thr 0.12", fontsize=7)
    ax1.set_xlabel("refinement RMS residual (m)")
    ax1.set_ylabel("density")
    ax1.set_xlim(0, 0.25)
    ax1.legend(frameon=False, fontsize=7)
    ax1.set_title("(a) residual separates right/wrong", fontsize=8.5)
    # (b) ROC curves: rms vs inlier vs search-time peak
    def roc(score, higher_better, label, color):
        y = np.array([1 if r["ok_rel"] else 0 for r in rows])
        s = np.array([r[score] for r in rows], dtype=float)
        if not higher_better:
            s = -s
        order = np.argsort(-s)
        y = y[order]
        tpr = np.cumsum(y) / max(y.sum(), 1)
        fpr = np.cumsum(1 - y) / max((1 - y).sum(), 1)
        ax2.plot(fpr, tpr, color=color, lw=1.8, label=label)

    roc("rms", False, "rms residual", "#2563eb")
    roc("inlier", True, "inlier ratio", "#10b981")
    roc("s_best", True, "search peak", "#9aa0a6")
    ax2.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax2.set_xlabel("false positive rate")
    ax2.set_ylabel("true positive rate")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.01)
    ax2.legend(frameon=False, fontsize=7, loc="lower right")
    ax2.set_title("(b) verify after refinement, not during search", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig4_accept.png")


# ---------------------------------------------------------------- 5b. z modes, single column
def fig_z_col():
    rc = json.load(open("experiments/a5/a5_z_refine.json"))["rows"]
    cl = json.load(open("experiments/a5/a5_z_closedloop.json"))
    modes = ["e_oracle", "e_refine", "e_anchor", "e_plane"]
    names = ["oracle", "refine", "anchor", "plane"]
    bad = [100 * np.mean([r[m] > 0.12 for r in rc]) for m in modes]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.0))
    cols = ["#6b7280", "#2563eb", "#f59e0b", C_BAD]
    ax1.bar(range(4), bad, color=cols, width=0.62)
    for i, v in enumerate(bad):
        ax1.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(names, fontsize=7.5)
    ax1.set_ylabel("bad frames (%)", fontsize=8)
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) vertical mode, 92 frames (end-to-end)", fontsize=8)
    lost = [cl[k]["lost"] for k in ["anchor", "refine", "plane"]]
    cols2 = ["#f59e0b", "#2563eb", C_BAD]
    ax2.bar(range(3), lost, color=cols2, width=0.6)
    for i, v in enumerate(lost):
        ax2.text(i, v + 15, str(v), ha="center", fontsize=7)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["anchor", "refine", "plane"], fontsize=7.5)
    ax2.set_ylabel("LOST frames", fontsize=8)
    ax2.set_ylim(0, max(lost) * 1.2 if max(lost) > 0 else 1)
    ax2.set_title("(b) closed loop, 2769 frames", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig5_z_col.png")


if __name__ == "__main__":
    fig_recovery()
    fig_basin()
    fig_speed()
    fig_accept()
    fig_z_col()
