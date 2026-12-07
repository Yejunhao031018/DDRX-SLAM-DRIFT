#!/usr/bin/env bash
# ============================================================================
# 用真实 loc_layer bag 回放定位层，并和原 bag 里的定位输出对比。
#
# 用法：
#   bash scripts/repro_bag.sh <bag> <prior_map_dir> [out_dir] [mode] [rate]
#   mode: time=同会话（地图 lidar_poses 按时间）；spatial=跨会话（按最近空间）
#   rate: rosbag play 倍速（默认 2）
#
# 说明：只回放 /cloud_registered + /aft_mapped_to_init；丢弃原 bag 的 /tf 和
#       /initialpose（旧 2D Pose 可能偏 6m，超出 ±5m 重定位窗口）。初值用
#       地图 lidar_poses 在 bag 起始时刻的位姿 +0.3m，由 scripts/bag_init.py 发布。
# ============================================================================
set -u

BAG="$1"
MAP_DIR="$2"
OUT="${3:-/tmp/opencode/bagtest_$(date +%H%M%S)}"
MODE="${4:-time}"
RATE="${5:-2}"

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS" || exit 1
mkdir -p "$OUT"

if [ ! -f "$BAG" ]; then echo "!! bag 不存在: $BAG" >&2; exit 2; fi
if [ ! -f "$MAP_DIR/all_downsampled_points.pcd" ]; then
  echo "!! 先验地图不存在: $MAP_DIR/all_downsampled_points.pcd" >&2; exit 2
fi

if printf '%s' "$PATH" | grep -qi 'conda'; then
  _NEW=""; _IFS="$IFS"; IFS=':'
  for _p in $PATH; do case "$_p" in *conda*|*anaconda*|*miniconda*) ;; *) _NEW="${_NEW:+$_NEW:}$_p";; esac; done
  IFS="$_IFS"; PATH="$_NEW"; export PATH; hash -r
fi
source /opt/ros/noetic/setup.bash
source "$WS/devel/setup.bash"

PORT=$((11800 + RANDOM % 150))
export ROS_MASTER_URI="http://127.0.0.1:${PORT}"
roscore -p "$PORT" > "$OUT/roscore.log" 2>&1 &
RC_PID=$!

LOC_PID=""; REC_PID=""
cleanup() {
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null
  [ -n "$LOC_PID" ] && kill "$LOC_PID" 2>/dev/null
  rosnode kill -a >/dev/null 2>&1
  [ -n "$RC_PID" ] && kill "$RC_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

sleep 3
rosparam set use_sim_time true

echo "== 过滤 bag 输入（只留点云 + 里程）：$BAG"
rosbag filter "$BAG" "$OUT/inputs.bag" \
  "topic == '/cloud_registered' or topic == '/aft_mapped_to_init'" \
  > "$OUT/filter.log" 2>&1

echo "== 起定位层（z_mode=${Z_MODE:-auto}, project=on, global_reloc=off）"
rosrun lidar_localization map_localizer.py \
  _prior_map:="$WS/$MAP_DIR/all_downsampled_points.pcd" \
  _z_mode:="${Z_MODE:-auto}" _plane_z:=0.0 _project_output_3dof:=true \
  _global_reloc_enable:=false \
  > "$OUT/loc.log" 2>&1 &
LOC_PID=$!

echo "== 等 /localization/ready ..."
for _ in $(seq 1 40); do
  timeout 2 rostopic echo -n1 /localization/ready 2>/dev/null | grep -q "data: True" && break
  sleep 1
done

echo "== 发干净初值（地图真值 +0.3m）"
INIT_EXTRA=""
[ "${INIT_FIRST:-0}" = "1" ] && INIT_EXTRA="--first"
/usr/bin/python3 scripts/bag_init.py --bag "$BAG" --map-dir "$MAP_DIR" $INIT_EXTRA > "$OUT/init.log" 2>&1
cat "$OUT/init.log"
sleep 1

echo "== 记录新定位输出"
rosbag record -O "$OUT/out.bag" /localization/pose /localization/status /tf \
  > "$OUT/record.log" 2>&1 &
REC_PID=$!
sleep 2

echo "== 回放 inputs.bag（rate=$RATE）"
rosbag play --clock --rate "$RATE" "$OUT/inputs.bag" > "$OUT/play.log" 2>&1
sleep 2
kill "$REC_PID" 2>/dev/null; REC_PID=""
kill "$LOC_PID" 2>/dev/null; LOC_PID=""
sleep 1

echo "== 评测"
/usr/bin/python3 scripts/eval_bag.py \
  --bag "$BAG" --prior-map-dir "$MAP_DIR" --out-bag "$OUT/out.bag" \
  --mode "$MODE" --out-csv "$OUT/eval.csv" --summary "$OUT/summary.txt" \
  | tee "$OUT/eval.log"

echo "== 输出目录: $OUT"
