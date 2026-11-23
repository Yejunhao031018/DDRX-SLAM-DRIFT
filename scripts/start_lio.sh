#!/usr/bin/env bash
# ============================================================================
# 终端 A：起 LIO（Livox MID-360 驱动 + FAST-LIVO2 纯 LIO）
# 产出话题（定位节点订阅）：
#   /cloud_registered      实时去畸变点云（camera_init 系）
#   /aft_mapped_to_init    LIO 里程位姿
# 用法：bash scripts/start_lio.sh
# ============================================================================
cd /home/yjh/fast_livo2_ws || exit 1

NAME="loc_$(date +%m%d_%H%M%S)"
echo "== LIO 结果暂存 map/$NAME（定位不需要，只是 run_mid360.sh 的副作用）"
echo "== 等待打印『已检测到 /livox/lidar』+ FAST-LIVO2 开始滚日志，再起终端 B"
bash scripts/run_mid360.sh "$NAME"
