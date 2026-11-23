#!/usr/bin/env bash
# ============================================================================
# 终端 B：起定位（先验地图配准 + 可选 Scan Context 全局重定位）
# 用法：
#   bash scripts/start_localization.sh
#       # 默认 map_1119_yjh_v4（当前验证地图；无 Scan Context，手动 2D Pose Estimate 给初值）
#   bash scripts/start_localization.sh map/map_xxx/all_downsampled_points.pcd
#   bash scripts/start_localization.sh map/map_xxx/all_downsampled_points.pcd map/map_xxx/scan_context_db.npz
# ============================================================================
cd /home/yjh/fast_livo2_ws || exit 1
source devel/setup.bash

MAP="${1:-map/map_1119_yjh_v4/all_downsampled_points.pcd}"
SC_DB="${2:-}"

case "$MAP" in
  /*) MAP_ABS="$MAP" ;;
  *)  MAP_ABS="$PWD/$MAP" ;;
esac

if [ ! -f "$MAP_ABS" ]; then
  echo "!! 先验地图不存在: $MAP_ABS" >&2
  echo "   现有地图：" >&2
  find "$PWD/map" -maxdepth 2 -name all_downsampled_points.pcd 2>/dev/null | sed 's/^/     /' >&2
  exit 1
fi

ARGS="prior_map:=$MAP_ABS"
if [ -n "$SC_DB" ] && [ -f "$SC_DB" ]; then
  case "$SC_DB" in
    /*) SC_ABS="$SC_DB" ;;
    *)  SC_ABS="$PWD/$SC_DB" ;;
  esac
  ARGS="$ARGS scan_context_db:=$SC_ABS"
  echo "== Scan Context: $SC_DB"
else
  echo "== Scan Context: 无（用 RViz 2D Pose Estimate 手动给初值）"
fi

echo "== prior_map: $MAP"
echo "== 等待打印『就绪：scan=/cloud_registered ...』(大图 20~30s)，再用 2D Pose Estimate 点初始位姿"
roslaunch lidar_localization localization.launch $ARGS
