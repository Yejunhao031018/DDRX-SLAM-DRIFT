#!/usr/bin/env python3
"""从 /tmp/opencode/a3_kdens.log 重建 a3_kicp_density.json。

原因：a3_kicp_density.py 只在跑完全部 4 组后才 dump，而第 4 组
(0.5m_lat0.75) 被手动中止，导致没有 JSON。前三组已经给出全部必要结论
（1.5m 相位依赖 / 1.0m 相位依赖 / 0.5m 全 0%），仅缺 0.5m_lat0.75。

provenance:
  fail / t_ms  <- 解析日志（程序解析，非手抄）
  fail_tk(1.5m) <- 从 a3_baselines.json 的 kicp_along 列补（同一配置）
  fail_tk(其他) <- 失败为 0 帧 / 日志未打印，留空数组
"""
import json
import re

LOG = "/tmp/opencode/a3_kdens.log"
OUT = "experiments/a3/a3_kicp_density.json"
BL = "experiments/a3/a3_baselines.json"

txt = open(LOG).read()
OFFS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
STEP_BY_NAME = {"1.5m": 1.5, "1.0m": 1.0, "0.5m": 0.5}

block = re.compile(
    r"### 种子 (\S+)m\s+K=(\d+)\s+(\d+) ms/d>0.*?\n((?:.*fail.*\n)+)")
configs = []
for m in block.finditer(txt):
    name = m.group(1) + "m"
    K = int(m.group(2))
    t_ms = float(m.group(3))
    per = {}
    for line in m.group(4).strip().splitlines():
        mm = re.match(r"\s*([\d.]+) m\s+fail\s+([\d.]+)%\s+\((\d+)/(\d+)\)", line)
        if not mm:
            continue
        off = float(mm.group(1))
        per[str(off)] = dict(fail=float(mm.group(2)) / 100.0,
                             n=int(mm.group(4)), fail_tk=[])
    step = STEP_BY_NAME[name]
    configs.append(dict(name=name, K=K, along_step=step, lat_step=1.5,
                        t_ms=t_ms, per_off=per, fail_mean_d_gt0=0.0))

# 1.5m 组的失败帧：从 a3_baselines.json 的 kicp_along 补
bl = json.load(open(BL))
clean = [r for r in bl["rows"] if r["base"] < 0.12]
for c in configs:
    if c["name"] == "1.5m":
        for off in OFFS:
            if off == 0.0:
                continue
            tks = [round(r["tk"]) for r in clean
                   if r[f"off{off}"]["kicp_along"] - r["base"] > 0.10]
            c["per_off"][str(off)]["fail_tk"] = tks

for c in configs:
    c["fail_mean_d_gt0"] = sum(
        c["per_off"][str(o)]["fail"] for o in OFFS if o > 0) / (len(OFFS) - 1)

out = dict(configs=configs, n=78, n_clean=69, offs=OFFS,
           source="parsed from a3_kdens.log; 0.5m_lat0.75 aborted (redundant)",
           note="fail_tk only filled for 1.5m (from a3_baselines.json); "
                "1.0m/0.5m either 0 failures or tk not logged")
json.dump(out, open(OUT, "w"), indent=1)

print(f"-> {OUT}")
print(f"{'种子':8s} {'K':>3s} {'ms':>6s} "
      + " ".join(f"{o:>5.1f}m" for o in OFFS[1:]) + "   均值")
for c in out["configs"]:
    print(f"{c['name']:8s} {c['K']:3d} {c['t_ms']:6.0f} "
          + " ".join(f"{100*c['per_off'][str(o)]['fail']:5.1f}%"
                     for o in OFFS[1:])
          + f"  {100*c['fail_mean_d_gt0']:5.1f}%")
