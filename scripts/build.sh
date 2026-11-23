#!/usr/bin/env bash
# ============================================================================
# FAST-LIVO2 (Livox MID-360, 纯 LiDAR-惯性建图) 一键构建脚本
# 目标环境: Ubuntu 20.04 + ROS Noetic
#
# 用法:
#   bash scripts/build.sh                # 全量构建
#   bash scripts/build.sh -j4            # 透传参数给 catkin_make
# ============================================================================
set -e

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "== 工作空间: $WS"

# ---------- 0. 环境净化：把 conda 从 PATH 里剔掉 ----------
# 本机装了 anaconda，其 python3.11 会盖过系统的 /usr/bin/python3(3.8)。
# ROS Noetic 的 catkin_pkg / em.py 只兼容 python3.8，用 conda 的 python 会出现
#   ImportError: cannot import name 'Sequence' from 'collections'
# 这里把含 conda 的 PATH 项过滤掉，并显式指定 PYTHON_EXECUTABLE。
if printf '%s' "$PATH" | grep -qi 'conda'; then
  echo "== 检测到 conda 环境，已从其屏蔽（ROS Noetic 需系统 python3.8）"
  _NEWPATH=""
  _IFS_OLD="$IFS"; IFS=':'
  for _p in $PATH; do
    case "$_p" in
      *conda*|*anaconda*|*miniconda*) ;;              # 丢弃
      *) _NEWPATH="${_NEWPATH:+$_NEWPATH:}$_p" ;;
    esac
  done
  IFS="$_IFS_OLD"
  PATH="$_NEWPATH"
  export PATH
  hash -r
fi
export PYTHON_EXECUTABLE="/usr/bin/python3"

# ---------- 1. ROS 环境 ----------
if [ -z "${ROS_DISTRO:-}" ]; then
  if [ -f /opt/ros/noetic/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/noetic/setup.bash
    echo "== 已加载 ROS Noetic"
  else
    echo "!! 未找到 /opt/ros/noetic，请先安装 ROS Noetic" >&2
    exit 1
  fi
fi

# ---------- 2. 依赖检查 ----------
missing=()
for pkg in ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-image-transport \
           ros-noetic-tf ros-noetic-eigen-conversions ros-noetic-cmake-modules \
           libpcl-dev libeigen3-dev libopencv-dev libapr1-dev; do
  dpkg -s "$pkg" >/dev/null 2>&1 || missing+=("$pkg")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "!! 缺少以下依赖，请先安装:" >&2
  echo "   sudo apt install ${missing[*]}" >&2
  exit 1
fi

if [ ! -f /usr/local/lib/liblivox_lidar_sdk_static.a ]; then
  echo "!! 未找到 Livox-SDK2 静态库 /usr/local/lib/liblivox_lidar_sdk_static.a" >&2
  echo "   livox_ros_driver2 依赖它。可编译安装 Livox-SDK2:" >&2
  echo "     cd ~/livox_ws/src/Livox-SDK2 && mkdir -p build && cd build \\" >&2
  echo "       && cmake .. && make -j\$(nproc) && sudo make install" >&2
  exit 1
fi

# ---------- 3. Sophus ----------
# FAST-LIVO2 需要"非模板 / 仅 double"的老版本 Sophus（上游 README 写的是 a621ff 提交）。
# 该提交在官方仓库已被历史重写、无法再 clone，因此本工作空间在 thirdparty/Sophus 内置了
# 与之 API 一致的老版本源码，无需联网、无需 sudo 安装。
SOPHUS_SRC="$WS/thirdparty/Sophus"
SOPHUS_PREFIX="$WS/thirdparty/sophus_install"

if [ ! -f "$SOPHUS_SRC/sophus/se3.h" ]; then
  echo "!! 缺少内置 Sophus 源码: $SOPHUS_SRC/sophus/se3.h" >&2
  exit 1
fi

NEED_SOPHUS=0
if [ ! -f "$SOPHUS_PREFIX/lib/libSophus.so" ]; then
  NEED_SOPHUS=1
elif [ -n "$(find "$SOPHUS_SRC/sophus" \( -name '*.cpp' -o -name '*.h' \) \
              -newer "$SOPHUS_PREFIX/lib/libSophus.so" -print -quit 2>/dev/null)" ]; then
  echo "== Sophus 源码有更新，重新编译"
  NEED_SOPHUS=1
fi

if [ "$NEED_SOPHUS" = "1" ]; then
  echo "== 编译 Sophus -> $SOPHUS_PREFIX"
  mkdir -p "$SOPHUS_PREFIX/lib" "$SOPHUS_PREFIX/include" \
           "$SOPHUS_PREFIX/share/sophus" "$SOPHUS_PREFIX/lib/cmake/Sophus"
  g++ -O3 -fPIC -shared -std=c++14 -Wno-deprecated-declarations \
      -I"$SOPHUS_SRC" -I/usr/include/eigen3 \
      "$SOPHUS_SRC/sophus/so2.cpp" \
      "$SOPHUS_SRC/sophus/se2.cpp" \
      "$SOPHUS_SRC/sophus/so3.cpp" \
      "$SOPHUS_SRC/sophus/se3.cpp" \
      -o "$SOPHUS_PREFIX/lib/libSophus.so"
  cp -r "$SOPHUS_SRC/sophus" "$SOPHUS_PREFIX/include/"

  # 生成 CMake 配置文件（catkin 里的 vikit / fast_livo 用 find_package(Sophus)）
  cat > "$SOPHUS_PREFIX/share/sophus/SophusConfig.cmake" <<EOC
# 由 scripts/build.sh 生成
set(Sophus_INCLUDE_DIR  "$SOPHUS_PREFIX/include" "/usr/include/eigen3")
set(Sophus_INCLUDE_DIRS "$SOPHUS_PREFIX/include" "/usr/include/eigen3")
set(Sophus_LIBRARIES    "$SOPHUS_PREFIX/lib/libSophus.so")
set(Sophus_LIBRARY      "$SOPHUS_PREFIX/lib/libSophus.so")
set(Sophus_LIBRARY_DIRS "$SOPHUS_PREFIX/lib")
set(Sophus_LIBRARY_DIR  "$SOPHUS_PREFIX/lib")
EOC
  cp "$SOPHUS_PREFIX/share/sophus/SophusConfig.cmake" \
     "$SOPHUS_PREFIX/lib/cmake/Sophus/SophusConfig.cmake"
fi

# ---- Sophus API 冒烟测试：确认 FAST-LIVO2/vikit 实际用到的接口都存在 ----
if [ "$NEED_SOPHUS" = "1" ] || [ ! -f "$SOPHUS_PREFIX/.api_ok" ]; then
  echo "== 校验 Sophus API（FAST-LIVO2 用到的接口）"
  TMP_API="$(mktemp /tmp/sophus_api_XXXX.cpp)"
  cat > "$TMP_API" <<'EOC'
#include <sophus/se3.h>
#include <Eigen/Core>
#include <iostream>
int main()
{
  Sophus::SE3  T(Eigen::Matrix3d::Identity(), Eigen::Vector3d(1, 2, 3));
  Sophus::SE3  inv  = T.inverse();
  Sophus::SE3  comp = T * inv;
  Eigen::Vector3d p  = T * Eigen::Vector3d(0, 0, 1);
  Eigen::Matrix3d R  = T.rotation_matrix();
  Eigen::Vector3d t  = T.translation();
  Sophus::SE3  E = Sophus::SE3::exp(Eigen::Matrix<double, 6, 1>::Zero());
  Eigen::Matrix<double, 6, 1> l = E.log();
  std::cout << "Sophus OK: " << comp.translation().norm() << " "
            << p.norm() << " " << R.trace() << " " << t.norm() << " "
            << l.norm() << std::endl;
  return 0;
}
EOC
  g++ -std=c++17 -I"$SOPHUS_PREFIX/include" -I/usr/include/eigen3 \
      "$TMP_API" -L"$SOPHUS_PREFIX/lib" -lSophus -o "${TMP_API%.cpp}.bin"
  LD_LIBRARY_PATH="$SOPHUS_PREFIX/lib:${LD_LIBRARY_PATH:-}" "${TMP_API%.cpp}.bin"
  rm -f "$TMP_API" "${TMP_API%.cpp}.bin"
  touch "$SOPHUS_PREFIX/.api_ok"
fi

# 注意：CMake 的 CMAKE_PREFIX_PATH 是 **分号** 分隔的列表（不是 PATH 那种冒号！）。
# catkin_make 会把环境变量原样传给 -DCMAKE_PREFIX_PATH，用冒号会让整串变成一个不存在的
# 路径（连 /opt/ros/noetic 一起失效），表现为 "find_package(catkin) failed"。
ROS_PREFIX="/opt/ros/noetic"
if [ ! -f "$ROS_PREFIX/share/catkin/cmake/catkinConfig.cmake" ]; then
  echo "!! 找不到 $ROS_PREFIX/share/catkin/cmake/catkinConfig.cmake，ROS 环境不完整" >&2
  exit 1
fi
# 保留已有的其它前缀，但把里面的冒号统一换成分号（避免同一个坑）
_EXISTING_PREFIXES="${CMAKE_PREFIX_PATH:-}"
_EXISTING_PREFIXES="${_EXISTING_PREFIXES//:/;}"
export CMAKE_PREFIX_PATH="$SOPHUS_PREFIX;$ROS_PREFIX${_EXISTING_PREFIXES:+;$_EXISTING_PREFIXES}"

# 双保险：把 Sophus 前缀也注册到 CMake 用户包注册表，
# 这样即使 CMAKE_PREFIX_PATH 被别的工具覆盖，find_package(Sophus) 仍能找到。
REG_DIR="$HOME/.cmake/packages/Sophus"
mkdir -p "$REG_DIR"
printf '%s' "$SOPHUS_PREFIX" > "$REG_DIR/fast_livo2_ws"

# ---------- 4. catkin_make ----------
cd "$WS"
if [ ! -e src/CMakeLists.txt ]; then
  echo "== 创建 src/CMakeLists.txt 软链"
  ln -s /opt/ros/noetic/share/catkin/cmake/toplevel.cmake src/CMakeLists.txt
fi

echo "== catkin_make ..."
catkin_make -DCMAKE_BUILD_TYPE=Release \
           -DPYTHON_EXECUTABLE=/usr/bin/python3 \
           -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" \
           "$@"

# 把本地 Sophus 放进 devel/lib，保证运行期一定能被加载
if [ -d "$WS/devel/lib" ] && [ -f "$SOPHUS_PREFIX/lib/libSophus.so" ]; then
  cp -f "$SOPHUS_PREFIX/lib/libSophus.so" "$WS/devel/lib/"
fi

echo
echo "== 构建完成"
echo "   使用前先加载环境: source $WS/devel/setup.bash"
echo "   运行建图:        bash $WS/scripts/run_mid360.sh"
