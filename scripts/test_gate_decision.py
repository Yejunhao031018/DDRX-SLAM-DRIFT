#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 OUT_OF_MAP 门控顺序修复（不依赖 ROS / 车机 / bag，纯逻辑复现）。

背景：map_localizer.on_scan 里，旧顺序是「inlier < out_of_map_inlier → OUT_OF_MAP
return」，静止冻结逻辑在后面的 elif 分支够不到 → 停车低 inlier 也判出图、停发位姿。
修复 = 在门控前插入「静止 + 有可信位姿 + 未超静止上限」的旁路，只判 DEGRADED。

这里把修复后的判定抽成纯函数 gate_decision()，穷举各状态组合，断言：
  * 停车(motion<gate) + 有 last_good + 未超静默 → DEGRADED（发布，不出图）
  * 在动(motion>=gate) + 低 inlier            → OUT_OF_MAP（红线：必报）
  * 停车但从未有 last_good                     → OUT_OF_MAP（无基准不能发伪位姿）
  * 停车但静止已超 motion_gate_max_still       → OUT_OF_MAP（长时间停仍配不上=真丢）
  * inlier 达标                               → 不进门控（正常 TRACKING）
"""
import sys

MOTION_GATE = 0.1
MAX_STILL = 10.0
OOI = 0.55


def gate_decision(inlier, motion, has_last_good, still_elapsed, is_first=False):
    """返回 'PASS'（不触发门控）/ 'DEGRADED'（冻结T仍发布）/ 'OUT_OF_MAP'。"""
    if is_first:
        return "PASS"                      # 首帧重定位不走门控
    if inlier >= OOI:
        return "PASS"
    # 修复：静止 + 有可信位姿 + 未超静默 → DEGRADED（仍发布）
    still_now = motion < MOTION_GATE
    still_long = still_now and still_elapsed is not None and still_elapsed >= MAX_STILL
    if still_now and has_last_good and not still_long:
        return "DEGRADED"
    return "OUT_OF_MAP"


def main():
    cases = [
        # (inlier, motion, has_last_good, still_elapsed, is_first, 期望)
        (0.30, 0.02, True,  2.0,  False, "DEGRADED"),   # 停车有基准→冻结发布
        (0.30, 0.60, True,  None, False, "OUT_OF_MAP"), # 在动低inlier→必报出图
        (0.30, 0.02, False, None, False, "OUT_OF_MAP"), # 停车无基准→不能发伪位姿
        (0.30, 0.02, True,  12.0, False, "OUT_OF_MAP"), # 长停仍配不上→真丢
        (0.90, 0.50, True,  None, False, "PASS"),       # inlier达标→正常
        (0.10, 0.00, False, None, True,  "PASS"),       # 首帧重定位→不门控
        (0.29, 0.55, True,  None, False, "OUT_OF_MAP"), # 场外伪匹配0.29 在动→拦
    ]
    bad = 0
    print("%-6s %-6s %-8s %-8s %-6s %-12s %-12s %s"
          % ("inlier", "motion", "last_gd", "still_s", "first", "期望", "得到", "OK"))
    for inl, mot, hg, sl, fi, exp in cases:
        got = gate_decision(inl, mot, hg, sl, fi)
        ok = (got == exp)
        bad += (not ok)
        print("%-6.2f %-6.2f %-8s %-8s %-6s %-12s %-12s %s"
              % (inl, mot, hg, str(sl), fi, exp, got, "✓" if ok else "✗"))
    print("\n结果：%d/%d 通过" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
