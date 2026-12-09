#!/usr/bin/env python3
"""从 experiments/a3/*.json 现算所有基线表，直接输出 LaTeX 行 + 控制台表。

原则：论文/看板里每一个数字都必须由这个脚本打印出来，不允许手抄。

数据源：
  a3_final_newmetric.json  主表权威（pure / ours，69 干净帧）
  a3_baselines.json        补充基线（ndt / kicp / kicp_along / sc_icp / sc_ours）
  a3_ndt_sweep.json        NDT 配置扫描（证明已把 NDT 调到最好）
  a3_kicp_density.json     多起点 ICP 密度-成本曲线（证明失败是格点相位）
  a3_yawstep*.json         yaw/平移步长（已有）

用法： python3 experiments/a3/a3_report_tables.py [--latex]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)


def L(p):
    return json.load(open(p, encoding="utf-8"))


FAIL, BASE = 0.10, 0.12
OFFS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
LATEX = "--latex" in sys.argv


def paired_binom(x, y):
    """配对二项检验：x/y 是等长布尔列表。返回 (b, c, p)。"""
    from scipy.stats import binomtest
    b = sum(1 for a, c in zip(x, y) if c and not a)
    c_ = sum(1 for a, c in zip(x, y) if a and not c)
    if b + c_ == 0:
        return b, c_, 1.0
    return b, c_, float(binomtest(b, b + c_).pvalue)


def main():
    A3 = L("experiments/a3/a3_final_newmetric.json")
    BL = L("experiments/a3/a3_baselines.json")
    SW = L("experiments/a3/a3_ndt_sweep.json")

    a3_clean = [r for r in A3["rows"] if r["base"] < BASE]
    bl_clean = [r for r in BL["rows"] if r["base"] < BASE]
    print(f"# a3_final_newmetric: n={len(A3['rows'])} clean={len(a3_clean)}")
    print(f"# a3_baselines:       n={len(BL['rows'])} clean={len(bl_clean)}")
    assert len(a3_clean) == len(bl_clean) == 69, "帧集合必须一致才能并表"

    # 帧集合一致性检查（tk 完全对齐）
    tk_a3 = np.array([r["tk"] for r in a3_clean])
    tk_bl = np.array([r["tk"] for r in bl_clean])
    assert np.allclose(tk_a3, tk_bl), "两套 JSON 的帧不一致"

    # ---------------------------------------------------------------- 表 1
    print("\n" + "=" * 92)
    print("TABLE: 有先验（truth+d）各方法的失败率，69 干净帧，fail:=e-base>0.10")
    print("=" * 92)
    methods = [("pure", "纯 ICP（单起点）"),
               ("ndt", "NDT（1.0m/eig0.50/3dof，已调优）"),
               ("kicp", "多起点 ICP K=9（世界轴±2m）"),
               ("kicp_along", "多起点 ICP K=15（沿航向±3m/1.5m）"),
               ("ours", "本文方法")]
    print(f"{'方法':34s} " + " ".join(f"{o:>5.1f}m" for o in OFFS) + "   ms/frame")
    rows_tex = []
    for key, name in methods:
        fails, times = [], []
        for off in OFFS:
            k = f"off{off}"
            fails.append(np.mean([r[k][key] - r["base"] > FAIL for r in bl_clean]))
            times.append(np.median([r[k][f"t_{key}"] if f"t_{key}" in r[k] else np.nan
                                    for r in bl_clean]))
        tkey = {"pure": "t_pure", "ndt": "t_ndt", "kicp": "t_kicp",
                "kicp_along": "t_kicp_along", "ours": None}[key]
        if key == "ours":
            ts = [np.median([r[f"off{o}"]["t_s"] + r[f"off{o}"]["t_f"] for r in bl_clean])
                  for o in OFFS]
        else:
            ts = [np.median([r[f"off{o}"][tkey] for r in bl_clean]) for o in OFFS]
        print(f"{name:34s} " + " ".join(f"{100*v:5.1f}%" for v in fails)
              + f"   {np.median(ts):.0f}")
        rows_tex.append((name, fails, float(np.median(ts))))

    # ---------------------------------------------------------------- 表 2
    print("\n" + "=" * 92)
    print("TABLE: 无先验（全局重定位），与 d 无关")
    print("=" * 92)
    sci = [r["e_sc_icp"] - r["base"] <= FAIL for r in bl_clean]
    sco = [r["e_sc_ours"] - r["base"] <= FAIL for r in bl_clean]
    b, c_, p = paired_binom(sci, sco)
    print(f"Scan Context → 单次 ICP   : 成功 {sum(sci)}/{len(sci)} = {100*np.mean(sci):.1f}%")
    print(f"Scan Context → 本文搜索   : 成功 {sum(sco)}/{len(sco)} = {100*np.mean(sco):.1f}%")
    print(f"配对: +{b} / -{c_}, 精确二项 p={p:.2e}")
    print(f"SC 检索成功率 {100*BL['sc_ok_rate']:.1f}%, 位置误差 p50 "
          f"{BL['sc_pos_err_p50']:.2f} / p90 {BL['sc_pos_err_p90']:.2f} m, "
          f"<2m {100*BL['sc_lt2m']:.0f}%")
    print(f"SC 单帧耗时 p50 {np.median([r['t_sc'] for r in bl_clean]):.1f} ms")

    # 位置误差分档
    print("\n-- 按 SC 位置误差分档 --")
    for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 1e9)):
        sub = [(s, o) for r, s, o in zip(bl_clean,
                                         [r["sc_pos_err"] for r in bl_clean], sco)
               if lo <= s < hi]
        if not sub:
            continue
        print(f"  [{lo},{hi if hi < 1e8 else 'inf'}) m: n={len(sub):2d} "
              f"SC+ours 成功 {100*np.mean([o for _, o in sub]):5.0f}%")

    # ---------------------------------------------------------------- 表 3
    print("\n" + "=" * 92)
    print("TABLE: NDT 配置扫描（证明已调到最好）")
    print("=" * 92)
    print(f"{'配置':36s} {'体素':>7s} {'d>0 均值':>9s} {'1.0m':>7s} {'2.0m':>7s} {'ms':>6s}")
    for z in SW["configs"]:
        print(f"{z['tag']:36s} {z['voxels']:7d} "
              f"{100*z['fail_mean_d_gt0']:8.1f}% "
              f"{100*z['per_off']['1.0']['fail']:6.1f}% "
              f"{100*z['per_off']['2.0']['fail']:6.1f}% {z['t_ms']:6.0f}")
    best = SW["configs"][0]
    print(f"\n最优 NDT: {best['tag']} -> d=1.0m {100*best['per_off']['1.0']['fail']:.1f}%, "
          f"d=2.0m {100*best['per_off']['2.0']['fail']:.1f}%, {best['t_ms']:.0f} ms")

    # ---------------------------------------------------------------- 表 4
    if os.path.exists("experiments/a3/a3_kicp_density.json"):
        KD = L("experiments/a3/a3_kicp_density.json")
        print("\n" + "=" * 92)
        print("TABLE: 多起点 ICP 的密度-成本-失败率（格点相位效应）")
        print("=" * 92)
        print(f"{'种子间距':14s} {'K':>4s} {'ms':>6s} "
              + " ".join(f"{o:>5.1f}m" for o in OFFS) + "   均值")
        for z in KD["configs"]:
            print(f"{z['name']:14s} {z['K']:4d} {z['t_ms']:6.0f} "
                  + " ".join(f"{100*z['per_off'][str(o)]['fail']:5.1f}%" for o in OFFS)
                  + f"  {100*z['fail_mean_d_gt0']:5.1f}%")
        # 相位检验：整数倍偏移 vs 半整数倍
        for z in KD["configs"]:
            step = z["along_step"]
            on = [o for o in OFFS if abs(o / step - round(o / step)) < 1e-6]
            off_ = [o for o in OFFS if o not in on]
            f_on = np.mean([z["per_off"][str(o)]["fail"] for o in on])
            f_off = np.mean([z["per_off"][str(o)]["fail"] for o in off_])
            print(f"  {z['name']:14s} 格点上({len(on)}档) {100*f_on:5.1f}%  "
                  f"格点间({len(off_)}档) {100*f_off:5.1f}%  差 {100*(f_off-f_on):+.1f}pp")

    # ---------------------------------------------------------------- LaTeX
    if LATEX:
        print("\n\n% ---- 以下直接粘进 main.tex ----")
        print(r"\begin{tabular}{lcccccc}")
        print(r"\toprule")
        print(r"offset $d$ (m) & 0.5 & 1.0 & 1.5 & 2.0 & 2.5 & 3.0\\")
        print(r"\midrule")
        for name, fails, _ in rows_tex:
            cells = " & ".join(f"{100*v:.0f}\\%" for v in fails)
            print(f"{name} & {cells}\\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


if __name__ == "__main__":
    main()
