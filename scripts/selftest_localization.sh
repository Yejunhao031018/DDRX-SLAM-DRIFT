#!/usr/bin/env bash
# =============================================================================
# 定位包 lidar_localization 离线自检（不需要 roscore / 不需要 LIO / 不需要编译）。
#
# 覆盖：
#   1. 合成数据 ICP（证明 SE(3) 配准正确性，0.00 cm 级）
#   2. 真实地图（map/route_base）单帧 ICP + yaw 搜索（跟踪 + 重定位）
#   3. 接线一致性：config 参数名 ↔ 代码读取 ↔ rviz 话题 ↔ launch
#
# 用法:
#   bash scripts/selftest_localization.sh [真实地图PCD路径]
# 退出码: 0 全过 / 1 有失败
# =============================================================================
set -uo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS" || exit 2

# 找一个带 numpy+scipy 的 python：优先 anaconda（DSH 壳里系统 python 读不到 .so，
# 用户真机终端里 system python 也行），兜底 system python3。
PY=""
for c in /home/yjh/anaconda3/bin/python /usr/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import numpy, scipy" 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[FAIL] 找不到带 numpy+scipy 的 python（先 source 你的 conda 环境）"
  exit 1
fi

LOC_MAP="${1:-map/route_base/all_downsampled_points.pcd}"
FAIL=0
ok()  { echo "[PASS] $*"; }
bad() { echo "[FAIL] $*"; FAIL=1; }

echo "== 1/3 合成数据 ICP 自检 =="
if "$PY" src/lidar_localization/scripts/map_localizer.py --self-test > /tmp/_sel_loc.log 2>&1; then
  ok "$(grep -o '平移误差 [0-9.]* cm，旋转误差 [0-9.]*°' /tmp/_sel_loc.log | head -1)"
else
  bad "合成 ICP 自检失败"; sed 's/^/      /' /tmp/_sel_loc.log
fi

echo "== 2/3 真实地图 ICP 自检（$LOC_MAP）=="
if [ -f "$LOC_MAP" ]; then
  if "$PY" src/lidar_localization/scripts/map_localizer.py --self-test-real "$LOC_MAP" \
      > /tmp/_sel_locreal.log 2>&1; then
    ok "跟踪 + yaw 搜索重定位都收敛（见上）"
  else
    bad "真实地图 ICP 自检失败"; sed 's/^/      /' /tmp/_sel_locreal.log
  fi
else
  echo "  [SKIP] 缺 $LOC_MAP，跳过真实地图自检"
fi

echo "== 3/3 接线一致性 =="
"$PY" - <<'EOF' > /tmp/_sel_locwire.log 2>&1
import sys, yaml
cfg = yaml.safe_load(open("src/lidar_localization/config/map_localizer.yaml")) or {}
src = open("src/lidar_localization/scripts/map_localizer.py").read()
bad = []
for k in cfg:
    if ('rospy.get_param("~%s"' % k) not in src:
        bad.append("yaml 参数 %s 在代码里没被读取" % k)
rviz = open("src/lidar_localization/rviz/localization.rviz").read()
for t in ("/prior_map_cloud", "/localization/aligned_cloud", "/localization/path"):
    if t not in rviz:
        bad.append("rviz 缺 topic %s" % t)
if "Fixed Frame: map" not in rviz:
    bad.append("rviz Fixed Frame 不是 map")
launch = open("src/lidar_localization/launch/localization.launch").read()
if "map_localizer.py" not in launch:
    bad.append("launch 没起 map_localizer.py")
if "parse_known_args" not in src:
    bad.append("没用 parse_known_args，会因 roslaunch 的 __name/__log 参数 exit 2")
if bad:
    print("; ".join(bad)); sys.exit(1)
print("参数名 / 话题 / 帧 / launch / 重映射参数 全部一致")
EOF
if [ $? -eq 0 ]; then
  ok "$(cat /tmp/_sel_locwire.log)"
else
  bad "接线不一致"; sed 's/^/      /' /tmp/_sel_locwire.log
fi

echo
if [ "$FAIL" = "0" ]; then
  echo "==== 定位包离线自检全部通过 ===="
  echo "在线运行: roslaunch lidar_localization localization.launch prior_map:=\$PWD/$LOC_MAP"
  exit 0
fi
echo "==== 有检查未通过 ===="
exit 1
