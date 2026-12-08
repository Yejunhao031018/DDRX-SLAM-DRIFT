#!/usr/bin/env python3
"""把闭环回放（repro_bag.sh）的 summary.txt 解析成 JSON，供看板读取。

用法：
  python3 experiments/a5/parse_closedloop.py <anchor_dir> <refine_dir> <plane_dir>
  python3 experiments/a5/parse_closedloop.py            # 用默认 /tmp/opencode/*_test

每个目录里须有 repro_bag.sh 生成的 summary.txt。字段：
  new_mean / new_median / new_p90 / new_max   有效段位置误差
  lost / tracking / inlier                    定位层状态
"""
import re
import sys
import json
import os

DEFAULTS = ["/tmp/opencode/zanchor_test", "/tmp/opencode/zrefine_test",
            "/tmp/opencode/zplane_test"]
NAMES = ["anchor", "refine", "plane"]


def parse_one(path):
    txt = open(os.path.join(path, "summary.txt"), encoding="utf-8").read()
    out = {}

    m = re.search(r"new\s+\(新T\):\s*mean\s+([\d.]+)\s+median\s+([\d.]+)\s+"
                  r"rmse\s+([\d.]+)\s+p95\s+([\d.]+)\s+max\s+([\d.]+)", txt)
    if m:
        out["new_mean"] = float(m.group(1))
        out["new_median"] = float(m.group(2))
        out["new_p95"] = float(m.group(4))
        out["new_max"] = float(m.group(5))
    m = re.search(r"LOST\s+(\d+),\s*TRACKING\s+(\d+),\s*inlier mean\s+([\d.]+)", txt)
    if m:
        out["lost"] = int(m.group(1))
        out["tracking"] = int(m.group(2))
        out["inlier"] = float(m.group(3))
    m = re.search(r"good segment:\s*(\d+)/(\d+)", txt)
    if m:
        out["good_segment"] = int(m.group(1))
        out["frames"] = int(m.group(2))
    return out


def main():
    dirs = sys.argv[1:4] if len(sys.argv) >= 4 else DEFAULTS
    res = {}
    for nm, d in zip(NAMES, dirs):
        if os.path.isfile(os.path.join(d, "summary.txt")):
            res[nm] = parse_one(d)
        else:
            res[nm] = {"missing": d}
    out = "experiments/a5/a5_z_closedloop.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print("->", out)
    for nm in NAMES:
        print(" ", nm, res[nm])


if __name__ == "__main__":
    main()
