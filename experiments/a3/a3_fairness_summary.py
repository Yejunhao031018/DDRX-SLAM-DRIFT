#!/usr/bin/env python3
"""汇总「公平性」账本：把串行/并行/常驻池/同核数四组数据合成一张表。

数据源：
  a3_pool_k15.json / a3_pool_k21.json / a3_pool_k39.json  常驻池墙钟 + CPU 秒
  a3_fairness.json                                       同核数 ours 搜索 vs kICP
  a3_final_newmetric.json                                部署耗时（search+refine）

输出： experiments/a3/a3_fairness_summary.json
（论文与看板只从这里取数，不手抄）
"""
import json

ROOT = "experiments/a3/"


def L(p):
    return json.load(open(ROOT + p))


pool = {15: L("a3_pool_k15.json"), 21: L("a3_pool_k21.json"), 39: L("a3_pool_k39.json")}
fair = L("a3_fairness.json")
deploy = L("a3_final_newmetric.json")

# 部署耗时：search + refine。口径 = 池化样本中位数（69 帧 x 6 个 d>0 偏移 = 414 样本），
# 与论文 §VII「14.5 + 47.9 = 62 ms」逐字一致；不要用「先按帧求中位再取中位」的双重中位，
# 那会得到 60.4 ms 并与正文冲突。
import numpy as np
OFFS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
rows = [r for r in deploy["rows"] if r["base"] < 0.12]
t_s = float(np.median([r[f"off{o}"]["t_s"] for r in rows for o in OFFS]))
t_f = float(np.median([r[f"off{o}"]["t_f"] for r in rows for o in OFFS]))
ours_total = t_s + t_f
n_time_samples = len(rows) * len(OFFS)

out = {
    "ours_deploy_ms": ours_total,
    "ours_search_ms": t_s,
    "ours_refine_ms": t_f,
    "ours_search_16core_ms": fair.get("ours_c16"),
    "ours_search_1core_ms": fair.get("ours_c1"),
    "single_refine_ms": fair["single_ms"],
    "n_time_samples": n_time_samples,
    "time_agg": "pooled-sample median over 69 clean frames x 6 offsets",
    "kicp": {},
}
for K, p in pool.items():
    out["kicp"][K] = dict(
        wall_ms=p["wall_ms"],
        cpu_s=p["cpu_seconds"],
        ratio_wall=round(p["wall_ms"] / ours_total, 1),
        ratio_cpu_budget=round(p["cpu_seconds"] / 0.100, 1),
        min_ms=p.get("min" ) or None,
    )

json.dump(out, open(ROOT + "a3_fairness_summary.json", "w"), indent=1)

print("=" * 78)
print("公平性账本（16 物理核场景，ours 已用多核 KD-tree）")
print("=" * 78)
print(f"ours 部署: 搜索 {t_s:.1f} + 精配 {t_f:.1f} = {ours_total:.0f} ms "
      f"(= {100*ours_total/100:.0f}% 预算)")
print(f"  搜索同核数(16) {fair.get('ours_c16'):.1f} ms, 单核 {fair.get('ours_c1'):.1f} ms")
print(f"单次精配(从偏移起点) {fair['single_ms']:.0f} ms")
print("-" * 78)
print(f"{'K':>4s} {'墙钟(16进程常驻池)':>20s} {'总CPU秒':>9s} {'/ours':>7s} {'/预算':>7s}")
for K in (15, 21, 39):
    z = out["kicp"][K]
    print(f"{K:4d} {z['wall_ms']:15.0f} ms {z['cpu_s']:8.2f}s {z['ratio_wall']:6.1f}x "
          f"{z['ratio_cpu_budget']:6.1f}x")
print("-" * 78)
print("结论：保证 0% 失败只在 K=39，代价 7x 墙钟 / 29x CPU 预算；"
      "K=15 便宜但格点相位外失败 16%")
print("-> a3_fairness_summary.json")
