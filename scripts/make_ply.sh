#!/usr/bin/env bash
# ============================================================================
# 把一次建图结果转成 PLY（CloudCompare / MeshLab 能直接打开；pcl_viewer 不能）。
#
# 用法:
#   bash scripts/make_ply.sh map/<名字>        # 用已去重的点云，秒级完成
#   bash scripts/make_ply.sh map/<名字> 0.05   # 指定体素，从原始点云重做（慢一些）
#   COLOR=z bash scripts/make_ply.sh map/<名字>  # 按高度着色（默认按 intensity 彩虹色，接近 rviz）
#
# 输出: map/<名字>/map.ply（指定体素时是 map_<体素>m.ply）
# ============================================================================
set -e

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${1:?用法: bash scripts/make_ply.sh map/<名字> [体素大小, 默认用已去重的点云]}"
LEAF="${2:-}"

if [ ! -d "$DIR" ]; then
  echo "!! 目录不存在: $DIR" >&2
  exit 1
fi
DIR="$(cd "$DIR" && pwd)"

# 默认用本仓库的 pcd_to_ply.py：它会把 intensity 彩虹色烤进顶点色，
# CloudCompare / MeshLab 打开就是彩色（观感接近 rviz）。COLOR=z 可按高度着色。
COLOR="${COLOR:-intensity}"

if [ -z "$LEAF" ]; then
  SRC="$DIR/all_downsampled_points.pcd"
  OUT="$DIR/map.ply"
  if [ ! -f "$SRC" ]; then
    echo "!! 找不到 $SRC（也没有指定体素大小来回退到原始点云）" >&2
    exit 1
  fi
  python3 "$WS/scripts/pcd_to_ply.py" "$SRC" "$OUT" 0.1 --color="$COLOR" | sed 's/^/   /'
else
  SRC="$DIR/all_raw_points.pcd"
  LEAF_TAG="$(awk -v l="$LEAF" 'BEGIN{printf "%.2f", l}')"
  OUT="$DIR/map_${LEAF_TAG}m.ply"
  if [ ! -f "$SRC" ]; then
    echo "!! 找不到 $SRC" >&2
    exit 1
  fi
  python3 "$WS/scripts/pcd_to_ply.py" "$SRC" "$OUT" "$LEAF" --color="$COLOR" | sed 's/^/   /'
fi

if [ -s "$OUT" ]; then
  echo "== PLY 已生成: $OUT ($(du -h "$OUT" | cut -f1))"
  echo "   CloudCompare $OUT"
else
  echo "!! 转换失败: $OUT" >&2
  exit 1
fi
