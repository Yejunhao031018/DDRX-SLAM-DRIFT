#!/usr/bin/env bash
# ============================================================================
# 复现定位回放验证（FAST-LIVO2 纯 LIO 产物 + 先验地图配准）
#
# 用法：
#   bash scripts/repro_localization.sh              # 跑 baseline + render + jump（约 4 分钟）
#   bash scripts/repro_localization.sh loop         # 走完整闭环（约 2 分钟）
#   bash scripts/repro_localization.sh drift        # 完整闭环 + 注入平滑 LIO 漂移
#   bash scripts/repro_localization.sh loopdrift    # 完整闭环 + 全程平滑 LIO 漂移（约 2 分钟）
#   bash scripts/repro_localization.sh offset       # 起始故意偏 3m/3°，看绿线从偏到收敛
#   bash scripts/repro_localization.sh loopoffset   # 完整闭环 + 起始偏 3m/3° + 全程漂移
#   bash scripts/repro_localization.sh baseline     # 只跑某一个：baseline|render|jump|moving|loop|drift|driftrw|loopdrift|offset|loopoffset|smoke
#
# 说明：
#   * 使用独立 ROS master 端口（默认随机空闲端口），不会干扰你已有的 roscore；
#     脚本结束时只关闭自己起的 master。
#   * 每个用例的完整日志和逐帧 CSV 落在 logs/repro_<时间>/ 下。
#   * exit=124 是 timeout 正常杀掉 roslaunch（定位节点会一直 spin），结果已经打印。
#   * 数值允许小幅波动（±0.01m / ±2s）；关键看：
#       baseline/render：位置均值是否 0.01~0.02m，后 20 帧是否 ≈0
#       jump：跳变后最大误差 ≈5m，收敛时间是否在 10s 量级，后 20 帧是否回到 ≈0
# ============================================================================
set -u

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS" || exit 1

MAP_DIR="${MAP_DIR:-$WS/map/map_1119_yjh_v4}"
PRIOR="${PRIOR:-$MAP_DIR/all_downsampled_points.pcd}"
CASE="${1:-all}"
MASTER_PORT="${MASTER_PORT:-$((11400 + RANDOM % 200))}"
OUT="$WS/logs/repro_$(date +%m%d_%H%M%S)"
mkdir -p "$OUT"

if [ ! -f "$PRIOR" ]; then
  echo "!! 先验地图不存在: $PRIOR" >&2
  echo "   现有地图：" >&2
  find "$WS/map" -maxdepth 2 -name all_downsampled_points.pcd 2>/dev/null | sed 's/^/     /' >&2
  exit 1
fi

# conda 的 python3.11 会盖过系统 python3.8；roslaunch 本身用 /usr/bin/python3，
# 但为稳妥还是把 conda 从 PATH 里过滤掉（与 run_mid360.sh 一致）。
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
# shellcheck disable=SC1091
source "$WS/devel/setup.bash"
export ROS_MASTER_URI="http://127.0.0.1:${MASTER_PORT}"

ROSCORE_PID=""
cleanup() {
  # 脚本用独立 master 端口，这里只清该 master 上的节点，不会误伤你其它 ROS 进程
  rosnode kill -a >/dev/null 2>&1
  if [ -n "$ROSCORE_PID" ] && kill -0 "$ROSCORE_PID" 2>/dev/null; then
    kill "$ROSCORE_PID" 2>/dev/null
  fi
}
trap cleanup EXIT INT TERM

# 端口上已经有 master 就复用，不再起第二个
if ! (exec 3<>"/dev/tcp/127.0.0.1/${MASTER_PORT}") 2>/dev/null; then
  roscore -p "$MASTER_PORT" > "$OUT/roscore.log" 2>&1 &
  ROSCORE_PID=$!
  for _ in $(seq 1 20); do
    if (exec 3<>"/dev/tcp/127.0.0.1/${MASTER_PORT}") 2>/dev/null; then break; fi
    sleep 0.5
  done
fi

run_case() {
  local name="$1"; shift
  local tmo="$1"; shift
  echo
  echo "================ $name ================"
  timeout "$tmo" roslaunch lidar_localization sim_replay.launch \
      map_dir:="$MAP_DIR" prior_map:="$PRIOR" rviz:=false \
      out_csv:="$OUT/${name}_ate.csv" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "  exit=$rc（124=timeout 正常结束）"
  grep -E "回放 [0-9]+ 帧|定位节点已就绪|已发初始位姿|回放结束|=== ATE|位置:|航向:|前 20|跳变后|重定位确认 " \
      "$OUT/$name.log" | tail -14
  rosnode kill -a >/dev/null 2>&1
  sleep 1
}

echo "地图目录 : $MAP_DIR"
echo "先验地图 : $PRIOR"
echo "日志目录 : $OUT"
echo "master   : $ROS_MASTER_URI"

case "$CASE" in
  all)
    run_case baseline 150 max_frames:=300
    run_case render   120 scan_mode:=render start_at:=80 max_frames:=100
    run_case jump     150 max_frames:=300 teleport_at:=150 teleport_dxyz:=5,0,0 teleport_mode:=odom
    ;;
  baseline) run_case baseline 150 max_frames:=300 ;;
  render)   run_case render   120 scan_mode:=render start_at:=80 max_frames:=100 ;;
  jump)     run_case jump     150 max_frames:=300 teleport_at:=150 teleport_dxyz:=5,0,0 teleport_mode:=odom ;;
  moving)   run_case moving   120 start_at:=150 max_frames:=100 ;;
  loop)     run_case loop     220 max_frames:=0 hz:=10 start_at:=80 ;;
  drift)    run_case drift    120 max_frames:=150 start_at:=150 hz:=10 \
                                 drift_mode:=smooth drift_xy:=3.0 drift_yaw:=5.0 drift_period:=30 ;;
  driftrw)  run_case driftrw  120 max_frames:=150 start_at:=150 hz:=10 \
                                 drift_mode:=randomwalk drift_xy:=1.0 drift_yaw:=1.5 drift_period:=120 ;;
  loopdrift) run_case loopdrift 240 max_frames:=0 hz:=10 start_at:=0 \
                                 drift_mode:=smooth drift_xy:=1.5 drift_yaw:=2.0 drift_period:=120 ;;
  offset)   run_case offset   100 max_frames:=100 start_at:=150 hz:=2 \
                                 init_err_xyz:=3.0,-2.0,0 init_err_yaw:=3.0 ;;
  loopoffset) run_case loopoffset 200 max_frames:=0 hz:=10 start_at:=150 \
                                 init_err_xyz:=3.0,-2.0,0 init_err_yaw:=3.0 \
                                 drift_mode:=smooth drift_xy:=1.5 drift_yaw:=2.0 drift_period:=120 ;;
  smoke)    run_case smoke     80 max_frames:=40 start_at:=80 ;;
  *)
    echo "未知用例: $CASE（baseline|render|jump|moving|loop|drift|driftrw|smoke|all）" >&2
    exit 2
    ;;
esac

echo
echo "完成。日志：$OUT"
echo "看某个用例的完整输出： less $OUT/<name>.log"
