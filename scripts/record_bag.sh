#!/usr/bin/env bash
# 录一段 MID-360 数据，便于离线调试/复现（不接雷达也可以回放验证流程）
#
# 用法: bash scripts/record_bag.sh [输出文件] [时长秒]
#   bash scripts/record_bag.sh ~/mid360_test.bag 60
#
# 回放:
#   roslaunch livox_ros_driver2 ... 不需要启动驱动
#   rosbag play ~/mid360_test.bag
#   roslaunch fast_livo mapping_mid360_lio.launch
set -e

OUT="${1:-$HOME/mid360_test.bag}"
DUR="${2:-60}"

# conda 的 python3.11 会盖过系统 python3.8，rosbag/roslaunch 需要 3.8
if printf '%s' "$PATH" | grep -qi 'conda'; then
  _NEWPATH=""; _IFS_OLD="$IFS"; IFS=':'
  for _p in $PATH; do
    case "$_p" in
      *conda*|*anaconda*|*miniconda*) ;;
      *) _NEWPATH="${_NEWPATH:+$_NEWPATH:}$_p" ;;
    esac
  done
  IFS="$_IFS_OLD"; PATH="$_NEWPATH"; export PATH; hash -r
fi

# shellcheck disable=SC1091
source /opt/ros/noetic/setup.bash

echo "== 录制 /livox/lidar /livox/imu -> $OUT (${DUR}s ，Ctrl-C 可提前结束)"
timeout "$DUR" rosbag record -O "$OUT" /livox/lidar /livox/imu || true
echo "== 完成: $OUT"
