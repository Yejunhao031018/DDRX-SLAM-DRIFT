#!/usr/bin/env bash
# 把当前工作空间同步到 GitHub 仓库 DDRX-SLAM-DRIFT
# 用法（在终端里，先进入工作空间）：
#   cd /home/yjh/fast_livo2_ws
#   bash scripts/sync_to_github.sh
# 或指定远程：bash scripts/sync_to_github.sh https://github.com/yejunhao031018/DDRX-SLAM-DRIFT.git
set -e
cd "$(dirname "$0")/.."

REMOTE="${1:-git@github.com:yejunhao031018/DDRX-SLAM-DRIFT.git}"

# 1. 初始化（若未初始化）并设置远程地址（已存在就改，避免残留旧地址）
if [ ! -d .git ]; then
    echo "== 初始化 git 仓库 =="
    git init
fi
if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$REMOTE"
else
    git remote add origin "$REMOTE"
fi

# 2. 暂存（.gitignore 已排除 build/devel/map/logs/__pycache__/*.pyc 等）
echo "== 暂存改动 =="
git add -A

# 3. 提交
if git diff --cached --quiet; then
    echo "没有新改动，跳过提交"
else
    git commit -m "定位系统完善：局部子图匹配+IMU运动门控+卡尔曼门控+FPFH全局重定位；建图/启动脚本；交接文档"
fi

# 4. 推送
echo "== 推送到 $REMOTE =="
git branch -M main 2>/dev/null || true
git push -u origin main

echo "== 完成 =="
git log --oneline -3
