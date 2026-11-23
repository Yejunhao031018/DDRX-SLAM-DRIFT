#!/usr/bin/env bash
# ============================================================================
# 一键运行: Livox MID-360 驱动 + FAST-LIVO2（纯 LiDAR-惯性建图）
#
# 用法:
#   bash scripts/run_mid360.sh                  # 名字=时间戳，例: 20261116_213045
#   bash scripts/run_mid360.sh lab_room_1       # 结果存到 map/lab_room_1/
#   bash scripts/run_mid360.sh lab_room_1 rviz:=false
#
# 结果（Ctrl-C 时自动写入）全部落在  map/<名字>/ 下，一个文件夹只放这一次运行的文件：
#   all_raw_points.pcd            原始点云（逐帧叠加）
#   all_downsampled_points.pcd    filter_size_pcd 体素去重后的点云
#   lidar_poses.txt               每帧位姿 timestamp x y z qx qy qz qw
#   run.log                       本次运行的完整终端输出（含残差等统计）
# 之后用 scripts/pcd_preview.py / pcd_to_ply.py / analyze_run.py 生成的派生文件
# 也会落在同一个文件夹里。
# ============================================================================
set -e

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# conda 的 python3.11 会盖过系统的 /usr/bin/python3(3.8)，roslaunch/rostopic 等
# ROS1 工具在 3.11 下无法导入 —— 这里把含 conda 的 PATH 项过滤掉。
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
# 本地编译的 Sophus 允许以额外路径兜底加载
export LD_LIBRARY_PATH="$WS/thirdparty/sophus_install/lib:${LD_LIBRARY_PATH:-}"

if ! command -v roslaunch >/dev/null 2>&1; then
  echo "!! 找不到 roslaunch，请检查 ROS 环境" >&2
  exit 1
fi

# ---------- 解析参数：第一个不像 roslaunch 参数（xxx:=yyy）的当作地图名字 ----------
NAME=""
LAUNCH_ARGS=()
for _a in "$@"; do
  if [ -z "$NAME" ] && [[ "$_a" != *":="* ]]; then
    NAME="$_a"
  else
    LAUNCH_ARGS+=("$_a")
  fi
done
if [ -z "$NAME" ]; then
  NAME="$(date +%Y%m%d_%H%M%S)"
fi
# 名字里只允许字母数字下划线短横线点，避免搞出奇怪的路径
if ! [[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "!! 地图名字只能包含字母/数字/下划线/短横线/点: '$NAME'" >&2
  exit 1
fi

MAP_ROOT="$WS/map"
OUT_DIR="$MAP_ROOT/$NAME"
if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]; then
  echo "== 目录已存在，直接覆盖: $OUT_DIR"
  rm -rf "$OUT_DIR"
fi
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/run.log"

# 终端输出同时写入该次运行的 run.log。
# tee 忽略 SIGINT：这样 Ctrl-C 之后 FAST-LIVO2 打印的存盘点数等信息也能落进日志。
# shellcheck disable=SC2094
exec > >(trap '' INT TERM; exec tee -a "$LOG") 2>&1

echo "=============================================================="
echo "== 本次地图名字 : $NAME"
echo "== 结果目录     : $OUT_DIR"
echo "== 日志         : $LOG"
echo "=============================================================="

DRV_PID=""
LC_PID=""
cleanup() {
  if [ -n "$LC_PID" ]; then
    echo "== 关闭在线回环节点 (pid=$LC_PID)"
    kill "$LC_PID" 2>/dev/null || true
  fi
  if [ -n "$DRV_PID" ]; then
    echo "== 关闭 Livox 驱动 (pid=$DRV_PID)"
    kill "$DRV_PID" 2>/dev/null || true
    wait "$DRV_PID" 2>/dev/null || true
  fi
  echo "== 结果已保存到: $OUT_DIR"
  ls -la "$OUT_DIR" 2>/dev/null | sed 's/^/   /'
}
trap cleanup EXIT INT TERM

# ---------- 起驱动前先确认雷达能通 ----------
CFG="$WS/src/livox_ros_driver2/config/MID360_config.json"
LIDAR_IP="$(grep -o '"lidar_ip":[^]]*' "$CFG" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
HOST_IP="$(grep -o '"host_ip"[^,]*' "$CFG" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
if [ -n "$LIDAR_IP" ]; then
  echo "== 雷达 IP: $LIDAR_IP   主机 IP: ${HOST_IP:-未知}"
  if ip -4 addr show | grep -q "inet ${HOST_IP}/"; then
    :
  elif [ -n "$HOST_IP" ]; then
    echo "!! 主机网卡上找不到 $HOST_IP，请先给网口配置静态 IP："
    echo "   nmcli con mod 'Wired connection 1' ipv4.method manual ipv4.addresses ${HOST_IP}/24 && nmcli con up 'Wired connection 1'"
  fi
  if ! ping -c 1 -W 1 "$LIDAR_IP" >/dev/null 2>&1; then
    echo "!! ping 不通 $LIDAR_IP —— 雷达可能没上电/网线没插好，或雷达 IP 被改过。"
    echo "   可以用下面这条扫一遍网段，找链路上真实存在的设备："
    echo "   python3 -c \"import socket;s=socket.socket(2,2);[s.sendto(b'x',('192.168.1.%d'%i,56100)) for i in range(1,255)]\" ; sleep 2; ip neigh show dev \$(ip route get $LIDAR_IP | grep -o 'dev [^ ]*' | cut -d' ' -f2)"
  fi
fi

echo "== 启动 Livox MID-360 驱动 (xfer_format=1 -> CustomMsg)"
roslaunch livox_ros_driver2 msg_MID360.launch xfer_format:=1 &
DRV_PID=$!

echo "== 等待驱动发布话题 ..."
for _ in $(seq 1 20); do
  if rostopic list 2>/dev/null | grep -q "^/livox/lidar$"; then
    echo "== 已检测到 /livox/lidar"
    break
  fi
  sleep 1
done

if ! rostopic list 2>/dev/null | grep -q "^/livox/lidar$"; then
  echo "!! 未检测到 /livox/lidar，请检查网线、主机网卡 IP（应为 192.168.1.2/24）" >&2
  echo "   以及 src/livox_ros_driver2/config/MID360_config.json 中的配置" >&2
fi

# ---------- 参数文件：默认用长距离鲁棒版，可用 config:=... 覆盖 ----------
CONFIG_FILE="mid360_lio_robust.yaml"
_has_config=0
for _a in "${LAUNCH_ARGS[@]:-}"; do
  case "$_a" in config:=*) CONFIG_FILE="${_a#config:=}"; _has_config=1 ;; esac
done
if [ "$_has_config" = "0" ]; then
  LAUNCH_ARGS+=("config:=$CONFIG_FILE")
fi
if [ -n "${KF_INTERVAL:-}" ] && [ "${KF_INTERVAL}" != "0" ]; then
  LAUNCH_ARGS+=("kf_interval:=$KF_INTERVAL")
  echo "== 关键帧间隔   : 每 $KF_INTERVAL 帧存一个（回环/PGO 用）"
fi
echo "== 参数文件     : $CONFIG_FILE  (对比基准可用 config:=mid360_lio.yaml)"

# ---------- 在线回环检测 + 位姿图（可选，松耦合后端） ----------
if [ "${LOOP_CLOSURE:-0}" = "1" ]; then
  echo "== 启动在线回环 + 位姿图节点（结果写 $OUT_DIR/loop_closure_online.txt）"
  /usr/bin/python3 -u "$WS/scripts/loop_closure_node.py" _out_dir:="$OUT_DIR" \
      > "$OUT_DIR/loop_closure_node.log" 2>&1 &
  LC_PID=$!
  sleep 2
fi

echo "== 启动 FAST-LIVO2 (img_en=0 -> ONLY_LIO), 结果目录: $OUT_DIR"
set +e
roslaunch fast_livo mapping_mid360_lio.launch pcd_dir:="$OUT_DIR" "${LAUNCH_ARGS[@]}"
RC=$?
set -e
echo "== 建图进程退出 (code=$RC)"

# ---------- 保存后自动转 PLY（给 CloudCompare / MeshLab 用；pcl_viewer 只认 pcd） ----------
# 直接拿已经体素去重过的 all_downsampled_points.pcd 转格式，秒级完成。
# NO_PLY=1 可跳过。若想要别的分辨率，用 scripts/make_ply.sh <目录> <体素>。
if [ "${NO_PLY:-0}" = "1" ]; then
  echo "== NO_PLY=1，跳过 PLY 转换"
elif [ -f "$OUT_DIR/all_downsampled_points.pcd" ]; then
  bash "$WS/scripts/make_ply.sh" "$OUT_DIR" || \
    echo "!! PLY 转换失败（不影响 pcd）: bash $WS/scripts/make_ply.sh $OUT_DIR" >&2
else
  echo "!! 没有找到 all_downsampled_points.pcd，跳过 PLY 转换"
fi

echo
echo "== 可以用下面这些命令查看/分析这次的结果:"
echo "   CloudCompare $OUT_DIR/map.ply                    # PLY（推荐，秒开）"
echo "   meshlab      $OUT_DIR/map.ply"
echo "   pcl_viewer   $OUT_DIR/all_downsampled_points.pcd # pcl_viewer 只认 pcd/vtk"
echo "   python3 $WS/scripts/pcd_preview.py $OUT_DIR/all_raw_points.pcd"
echo "   bash    $WS/scripts/make_ply.sh $OUT_DIR 0.05    # 想要更细的 PLY"
echo "   python3 $WS/scripts/analyze_run.py --dir $OUT_DIR"
if [ "${LOOP_CLOSURE:-0}" = "1" ]; then
  echo "   # 在线回环结果: $OUT_DIR/loop_closure_online.txt"
  echo "   # 回环日志      : $OUT_DIR/loop_closure_node.log"
  echo "   rosrun rviz rviz -d $WS/src/FAST-LIVO2/rviz_cfg/map_viewer.rviz  # 看 /loop_closure/path"
fi
exit "$RC"
