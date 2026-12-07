# fast_livo2_ws —— FAST-LIVO2 + Livox MID-360 纯 LiDAR-惯性**建图 + 定位**工作空间

把 **FAST-LIVO2** 改造成「**只用 Livox MID-360（自带 IMU）建图**」的形态：
关闭视觉分支（`img_en: 0`），算法内部自动进入 `ONLY_LIO` 模式（即 FAST-LIO2 那样的
LiDAR-Inertial 建图），因此**不需要相机、不需要图像话题、不需要相机标定**。
在此之上另有一个**独立的定位包** `lidar_localization`：只订阅 LIO 产物，把实时点云配准到
建图存下的先验地图上，输出 `map` 系位姿并实时校正 LIO 漂移（**不改动建图代码**）。

## 当前状态一览（2026-12-07）

| 环节 | 状态 | 关键结论 |
|---|---|---|
| MID-360 纯 LIO 建图 | ✅ 可用 | 462 m 室外环线回环误差 1.73 m（0.37%）；1 km 高动态环线 70.5 m（6.75%） |
| 抗长距离漂移（ZUPT / 退化检测 / 鲁棒参数） | ✅ 已内置 | 只治"静止零速"与退化方向，**治不了姿态误差沿航程积分** |
| 定位层（相关匹配 + 局部子图 + 卡尔曼门控） | ✅ 可用 | 真实 bag 回放有效段 mean 0.09 m / p95 0.36 m / max 0.93 m，yaw 0.03° |
| `z_mode=auto` z 策略 | ✅ 新默认 | 按地面网格质量自动选 ground/plane，v4 选 ground、z 已漂图退回 plane |
| LOST 自恢复 + LIO 健康分层 | ✅ 新增 | 8 m 跳变：从"22 m 不收敛"变为"8.2 s 冻结 → 自动找回 → 15.1 s 收敛 <0.5 m" |
| 回环检测 + 位姿图 PGO | ⚠️ 离线可用、不能接入 | PGO 数学与 ICP 正常，但 Scan Context 在本场景无区分度（见 §4.5 警告） |
| 全局重定位（SC / FPFH） | ❌ 默认关闭 | 自相似场景必锁伪解，`lost_reloc_enable: false` |

**一句话**：xy/yaw 定位已经可交付；**z 与长距离漂移的根因在上游 LIO**，只能靠重建图带地形、
回环 PGO（需换更强的候选检索）、或 GPS 绝对参考解决。

```
fast_livo2_ws/
├── src/
│   ├── FAST-LIVO2/                  # hku-mars/FAST-LIVO2 (main) + MID-360 适配补丁
│   │   ├── config/mid360_lio.yaml          # ★ MID-360 纯 LIO 参数
│   │   ├── config/mid360_lio_robust.yaml   #   抗长距离漂移的鲁棒参数（ZUPT + 退化检测）
│   │   ├── config/camera_no_cam.yaml       #   占位相机内参（vitik 加载器强制要求）
│   │   ├── launch/mapping_mid360_lio.launch
│   │   └── rviz_cfg/mid360_lio.rviz        #   去掉图像面板的 rviz 配置
│   ├── lidar_localization/          # ★ 定位层（独立包，只订阅 LIO 产物，不改建图代码）
│   │   ├── config/map_localizer.yaml       #   配准 + z_mode + LOST 恢复 + 门控参数
│   │   ├── launch/                         #   localization / sim_localization / sim_replay
│   │   └── scripts/map_localizer.py        #   先验地图配准 + 3-DOF 卡尔曼门控
│   ├── livox_ros_driver2/           # Livox 官方 MID-360 驱动（ROS1 版）
│   ├── rpg_vikit/                   # vikit_common / vikit_ros（FAST-LIVO2 依赖）
│   └── CMakeLists.txt -> /opt/ros/noetic/share/catkin/cmake/toplevel.cmake
├── thirdparty/
│   └── Sophus/                      # 非模板老版本 Sophus 源码（已被 FAST-LIVO2 内置使用）
├── scripts/
│   ├── build.sh                     # 一键：编译 Sophus + catkin_make
│   ├── run_mid360.sh                # 一键：起驱动 + 起建图
│   ├── record_bag.sh                # 录一段 MID-360 数据
│   ├── loop_closure.py              # 离线回环检测 + 位姿图优化（Scan Context + ICP + LM）
│   ├── loop_closure_node.py         # 在线回环后端（独立 ROS 节点，松耦合）
│   ├── selftest_localization.sh     # 定位包离线自检（不需要 ROS/LIO）
│   ├── repro_localization.sh        # 仿真回放回归用例（loop/drift/offset…）
│   ├── repro_bag.sh + eval_bag.py   # 真实 bag 回放定位层 + ATE 评测
│   └── sync_to_github.sh            # 同步到 GitHub 仓库
├── docs/                            # 结果与交接文档（见下方"文档索引"）
│   ├── 工作交接.md                  #   交接主文档（架构 / 参数 / 教训 / 改动清单）
│   ├── 交接_定位.md                 #   定位层专项交接
│   └── RESULTS_bag.md               #   真实 bag 回放评测结果与离线 PGO 验证
└── README.md
```

**文档索引**：README 讲"怎么用、怎么验证"；具体实测数字与踩坑记录在 `docs/`：
`docs/工作交接.md`（总交接，§12 改动清单、§12A 2026-12-07 追加）、
`docs/RESULTS_bag.md`（真实 bag 回放 ATE、离线回环 + PGO 可行性验证）、
`docs/交接_定位.md`（定位层专项）。

## 1. 环境要求

- Ubuntu 20.04 + ROS Noetic
- PCL ≥ 1.8、Eigen ≥ 3.3、OpenCV ≥ 4.2
- Livox-SDK2 已安装到 `/usr/local`（`/usr/local/lib/liblivox_lidar_sdk_static.a`，`livox_ros_driver2` 依赖它）
- 依赖 apt 包：

```bash
sudo apt install ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-image-transport \
                 ros-noetic-tf ros-noetic-eigen-conversions ros-noetic-cmake-modules \
                 libpcl-dev libeigen3-dev libopencv-dev libapr1-dev
```

## 2. 构建

```bash
cd ~/fast_livo2_ws
bash scripts/build.sh
```

脚本做三件事：

1. 检查 ROS / apt 依赖 / Livox-SDK2；
2. 用 g++ 把 `thirdparty/Sophus` 编译成 `thirdparty/sophus_install/lib/libSophus.so`
   并生成 `SophusConfig.cmake`（**不需要 sudo，也不需要联网**）；
3. `catkin_make` 编译 `livox_ros_driver2`、`rpg_vikit`、`FAST-LIVO2`。

完成后：

```bash
source ~/fast_livo2_ws/devel/setup.bash
```

> **关于 Sophus**：上游 README 要求 `git checkout a621ff` 的老版本 Sophus，
> 但该提交在官方仓库（strasdat/Sophus）已被历史重写、现已无法 clone。
> 因此工作空间内置了一份与之 API 一致的 2011 年代非模板版本源码（`thirdparty/Sophus`），
> 由 `build.sh` 直接编译，不依赖网络。若你本地已装有匹配版本的 Sophus，
> 可改用系统的：`sudo make install` 后删除 `thirdparty/sophus_install` 并去掉构建脚本里的
> `CMAKE_PREFIX_PATH` 前缀。

## 3. 运行（MID-360 建图）

### 3.1 先确认雷达网络

MID-360 出厂默认：雷达 `192.168.1.121`，主机网卡 `192.168.1.2`。
配置在 `src/livox_ros_driver2/config/MID360_config.json`。
把主机网卡设为静态 IP `192.168.1.2/24`，并确认 `ping <雷达IP>` 通。

> **本机实测（2026-11-16）**：这台机器上的 MID-360 实际 IP 是 **`192.168.1.157`**
> （不是出厂默认的 `.121`，出厂后改过），配置里已按 `.157` 写好。
> 网卡为 `enp5s0`（RTL8125），静态 IP 由 NetworkManager 的 `Wired connection 1` 提供。

**不知道雷达当前 IP 时**，不用 root 也能在链路里把它扫出来
（向整个网段各发一个 UDP 包触发内核 ARP 解析，然后看 ARP 表里谁给了 MAC）：

```bash
python3 - <<'EOF'
import socket, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for i in range(1, 255):
    s.sendto(b'\x00'*8, ("192.168.1.%d" % i, 56100))
time.sleep(3)
for line in open("/proc/net/arp"):
    p = line.split()
    if len(p) >= 6 and p[5] == "enp5s0" and not p[3].startswith("00:00"):
        print(p[0], p[3])
EOF
```

出来哪个 IP，就把它同时填进 `MID360_config.json` 的 `host_net_info[].lidar_ip`
和 `lidar_configs[].ip` 两处（脚本 `run_mid360.sh` 会自动读出来 ping 一次做体检）。

### 3.2 一键启动（带地图名字）

```bash
bash ~/fast_livo2_ws/scripts/run_mid360.sh <名字>
# 例：
bash ~/fast_livo2_ws/scripts/run_mid360.sh lab_room_1
bash ~/fast_livo2_ws/scripts/run_mid360.sh outdoor_loop rviz:=false
bash ~/fast_livo2_ws/scripts/run_mid360.sh            # 不给名字 -> 用时间戳，如 20261116_213045
```

**每次运行的结果都单独落在 `map/<名字>/` 里，一个文件夹只放这一次运行的文件**：

```
map/
├── lab_room_1/
│   ├── all_raw_points.pcd            原始点云（逐帧叠加）
│   ├── all_downsampled_points.pcd    filter_size_pcd 体素去重后的点云
│   ├── map.ply                       ↑ 自动转出的 PLY（CloudCompare / MeshLab 用）
│   ├── lidar_poses.txt               每帧位姿 timestamp x y z qx qy qz qw
│   └── run.log                       本次运行的完整终端输出（含残差统计）
└── outdoor_loop/
    └── ...
```

脚本依次执行：

1. 解析名字 → 建 `map/<名字>/`（**同名且非空会直接报错退出**，不覆盖已有地图）；
2. 把终端输出同时 tee 进 `map/<名字>/run.log`（tee 忽略 SIGINT，Ctrl-C 之后的存盘信息也能落进日志）；
3. 读配置里的雷达/主机 IP 并 ping 一次（不通会给出排查提示）；
4. `roslaunch livox_ros_driver2 msg_MID360.launch xfer_format:=1`
   —— **`xfer_format` 必须为 1（CustomMsg 格式）**，否则算法拿不到逐点时间戳
   （`offset_time`），无法做点云去畸变；
5. `roslaunch fast_livo mapping_mid360_lio.launch pcd_dir:=<绝对路径>` —— 建图 + rviz；
6. **Ctrl-C 存盘后自动转 PLY**：把 `all_downsampled_points.pcd` 转成同目录的 `map.ply`
   （秒级；`NO_PLY=1 bash scripts/run_mid360.sh ...` 可跳过）。

> 名字只允许字母/数字/下划线/短横线/点。除名字外，其余参数原样透传给 roslaunch（如 `rviz:=false`）。
>
> 脚本会把 conda 从 `PATH` 里剔除：本机 anaconda 的 python3.11 会让
> `roslaunch` / `rostopic` 直接导入失败（ROS Noetic 只支持系统 python3.8）。
>
> 输出目录是通过 ROS 参数 `pcd_save/pcd_dir` 传进算法的（`LIVMapper` 读取后
> 自动 `mkdir -p`）；手动 `roslaunch` 时同样可以 `pcd_dir:=/abs/path/` 指定，
> 不指定则回退到 `src/FAST-LIVO2/Log/pcd/`。

### 3.3 或者开两个终端手动跑

### 3.3 只用 roslaunch（不用脚本）

**一条命令全起**（驱动 + 建图，等价 3.2 的第 4~5 步）：

```bash
source /opt/ros/noetic/setup.bash
source ~/fast_livo2_ws/devel/setup.bash

roslaunch fast_livo mid360_lio_all.launch \
    pcd_dir:=$HOME/fast_livo2_ws/map/my_run        # 绝对路径！
# 不开 rviz:
roslaunch fast_livo mid360_lio_all.launch pcd_dir:=$HOME/fast_livo2_ws/map/my_run rviz:=false
```

或者**两个终端分开跑**：

```bash
# 终端 A：驱动
roslaunch livox_ros_driver2 msg_MID360.launch xfer_format:=1

# 终端 B：建图（不指定 pcd_dir 就落到 Log/pcd/）
roslaunch fast_livo mapping_mid360_lio.launch pcd_dir:=$HOME/fast_livo2_ws/map/my_run
```

Ctrl-C 同样会自动存盘到 `pcd_dir`。与脚本相比少的几件事（需要自己补）：

| 脚本帮你做的 | 只用 roslaunch 时 |
|---|---|
| 建目录 + 同名保护 | 自己 `mkdir -p`；同名会直接覆盖 |
| `run.log` | 自己加 `2>&1 \| tee ...` |
| 雷达 ping 体检 | 自己 `ping` |
| 存盘后自动转 `map.ply` | `bash scripts/make_ply.sh map/my_run` |

> `pcd_dir` 一定要给**绝对路径**：roslaunch 下节点的工作目录不是你的 shell 当前目录。
> 也可以 `pcd_dir:=$(pwd)/map/my_run`。
>
> conda 处于激活状态时，`roslaunch` 会因 python3.11 起不来，先执行：
> `export PATH=$(echo $PATH | tr ':' '\n' | grep -v conda | paste -sd:)`

### 3.4 确认数据是否正常

```bash
rostopic hz   /livox/lidar        # ≈ 10 Hz
rostopic hz   /livox/imu          # ≈ 200 Hz
rostopic info /livox/lidar        # Type 应为 livox_ros_driver2/CustomMsg
rostopic hz   /cloud_registered   # 建图输出（约 10 Hz）
```

rviz 中 `Fixed Frame = camera_init`；`/cloud_registered` 逐渐累积成地图、`/path` 画出轨迹即正常。

## 4. 建图结果保存

`mid360_lio.yaml` 中 `pcd_save/pcd_save_en: true`、`interval: -1`，**Ctrl-C 退出建图时**自动保存到
本次运行的目录 `map/<名字>/`（见 3.2）：

| 文件 | 内容 |
|---|---|
| `all_raw_points.pcd` | 原始点云（**每帧点云逐帧叠加**，静止会重复堆点，可能几百 MB~GB） |
| `all_downsampled_points.pcd` | 按 `pcd_save/filter_size_pcd` 体素去重后的版本（本仓库新增，见 5.2） |
| `lidar_poses.txt` | 每帧位姿：`时间戳 x y z qx qy qz qw` |
| `run.log` | 本次运行的完整终端输出 |

> 目录由 ROS 参数 `pcd_save/pcd_dir` 决定；不传该参数时回退到
> `src/FAST-LIVO2/Log/pcd/`（`ROOT_DIR` 编译期指向源码目录）。

### 4.1 怎么看点云（让 PLY 打开就和 rviz 一样）

rviz 里 `/cloud_registered` 的观感是 **intensity 彩虹色 + 黑色背景 + 小点**。PLY 本身
不带颜色时，CloudCompare / MeshLab 只能单色或按高度着色，看着就"不像"了。所以
`make_ply.sh` / `pcd_to_ply.py` 现在会把颜色**烤进顶点色**（uchar red/green/blue）：

```bash
M=~/fast_livo2_ws/map/<名字>

# 生成彩色 PLY（默认按 intensity 自适应分位着色，效果最接近 rviz）
bash ~/fast_livo2_ws/scripts/make_ply.sh $M
# 想按高度着色 / 想要 rviz 原始的 5~159 区间 / 想要更细
COLOR=z   bash ~/fast_livo2_ws/scripts/make_ply.sh $M
python3 ~/fast_livo2_ws/scripts/pcd_to_ply.py $M/all_downsampled_points.pcd $M/map_rviz.ply 0.1 --int-range=rviz
python3 ~/fast_livo2_ws/scripts/pcd_to_ply.py $M/all_raw_points.pcd $M/map_5cm.ply 0.05
```

**① 最像 rviz 的做法：直接在 rviz 里看这张地图**

```bash
roscore &
rosrun pcl_ros pcd_to_pointcloud $M/all_downsampled_points.pcd 0.5 _frame_id:=camera_init
rviz -d ~/fast_livo2_ws/src/FAST-LIVO2/rviz_cfg/map_viewer.rviz
```

`map_viewer.rviz` 就是照建图时的配置做的：黑背景、PointCloud2、Intensity + rainbow、
点大小 2 px。点大小/彩虹区间都能在 rviz 面板里直接调。

**② CloudCompare**（`CloudCompare $M/map.ply`）

- 颜色会自动显示（PLY 里带 RGB）；若显示成灰色，检查右侧 Properties 里 `RGB` 是否可见；
- **变好看的关键是把背景调黑**：`Display` 菜单 → `Display Options`（或工具栏）里把背景改成黑色；
- 点太小：`Display` 菜单里的点大小设置 / 左上角工具栏调 point size；
- 只做查看和测量的话这就够了；想按高度配色，用上面 `COLOR=z` 生成的那份。

**③ MeshLab**（`meshlab $M/map.ply`）

- 顶点色默认就显示；
- 点太小：`Render` 里调 Point Size；背景：`Render` → `BackGround` 改成黑色；
- 需要法线/网格化时：`Filters → Normals, Curvatures and Orientation → Compute normals for point sets`。

**④ pcl_viewer**（只认 .pcd/.vtk，不支持 PLY）

```bash
pcl_viewer $M/all_downsampled_points.pcd     # 窗口里按 5 切颜色、h 看帮助
```

**⑤ 不开 GUI：出 PNG**

```bash
python3 ~/fast_livo2_ws/scripts/pcd_preview.py $M/all_raw_points.pcd
```

### 4.2 一次运行的量化体检

```bash
# 直接指目录：自动找 all_raw_points.pcd / lidar_poses.txt / run.log
python3 scripts/analyze_run.py --dir map/<名字>
```

输出点云规模/体素去重率/空间范围、轨迹路程/离起点最远距离/回环误差/运动帧占比、
LIO 残差均值与最大值、退化帧数，并给出「这次是走场还是原地」的结论与调参建议。

### 4.3 点云后处理

先说结论：**后处理能清噪声和重影，但修不了漂移**。地图整体扭曲（墙被叠成两层、
回到起点差几米）是里程计问题，只能靠调参 / 降速 / 回环重定位解决，滤波只会让扭曲的地图更干净。

`scripts/postprocess_map.py` 把常用步骤串成一条流水线（每步都能单独开关）：

```bash
# ① 保守清洗：只去离群点（噪声点、飞点）
python3 scripts/postprocess_map.py --input map/<名字>/map.ply

# ② 要"能用的区域"：只留轨迹 40 m 内 + 相对轨迹高度 dz∈[-2,6] m 的结构 + 去离群
python3 scripts/postprocess_map.py --input map/<名字>/map.ply \
        --traj-radius 40 --local-dz -2 6 --sor-k 8 --sor-std 1.0 \
        --out map/<名字>/map_near.ply

# ③ 再压实（统一到 5 cm 点间距）
python3 scripts/postprocess_map.py --input map/<名字>/map.ply \
        --traj-radius 40 --local-dz -2 6 --voxel 0.05 --out map/<名字>/map_5cm.ply
```

| 步骤 | 参数 | 作用 / 什么时候用 |
|---|---|---|
| 轨迹圆柱裁剪 | `--traj-radius R` | 只留轨迹 R 米内。清除远处虚点、大范围飞点 |
| **局部高度带** | `--local-dz MIN MAX` | 按 `z - 最近轨迹点 z` 裁剪。**SLAM 垂直重影（地板/天花板叠层）只能靠它** |
| 全局盒裁剪 | `--max-range`、`--zmin/--zmax` | 明确知道 ROI 时用 |
| 统计离群点 SOR | `--sor-k 8 --sor-std 1.0` | 每点看 K 近邻平均距离，偏大判噪声。系数越小删得越狠 |
| 半径离群点 ROR | `--ror-radius 0.3 --ror-minpts 3` | 半径内邻居太少就删，清孤立点簇 |
| 体素下采样 | `--voxel 0.05` | 统一点间距、压体积、方便传输 |

本机其它可用的后处理工具：

```bash
# PCL 命令行（pcl-tools 1.10，本机都有）
pcl_outlier_removal        # SOR / ROR
pcl_passthrough_filter     # 单轴直通裁剪
pcl_radius_filter          # 半径滤波
pcl_progressive_morphological_filter   # 地面分离（PMF）
pcl_sac_segmentation_plane # RANSAC 平面（找地面/墙面）
pcl_normal_estimation      # 法线
# CloudCompare：Tools > Clean > SOR/ROR、Edit > Crop、Cross Section 切片、
#                qCSF 插件做地面滤波、qM3C2 比两次建图的差异、Fine registration(ICP) 精配准
# MeshLab：Filters > Normals... 算法线、Surface Reconstruction: Screened Poisson 建网格
```

### 4.4 抗长距离漂移：ZUPT + 退化检测 + 鲁棒参数（本仓库新增）

背景：实测一次 1 km 室外环线（均速 2.25 m/s、峰值 6.4 m/s、姿态 roll ±23°/pitch 34.5°），
纯 LIO 回环误差 **70.5 m（6.75%）**，而同配置 462 m 走路那次只有 0.37%。逐帧残差全程
0.014~0.018、无退化告警、无跳变——说明不是匹配失败，而是**递推误差累积**
（这套算法没有回环/位姿图）。下面三件事是从算法层面直接抑制它的：

**① ZUPT 零速更新**（`src/LIVMapper.cpp`）
静止/悬停时纯递推估计没有任何观测，速度误差会积分成位置漂移。做法是：用最近 0.5 s
的 IMU 窗口方差判断静止，连续静止够久后把「v = 0」当成一次观测做卡尔曼更新
（位置/姿态/偏置通过协方差交叉项一起被修正），并带安全限幅（单帧速度纠正 ≤ max_vel、
位置纠正 ≤ 5 cm），避免误判掐断真实运动。

**② 退化方向检测 + 阻尼**（`src/voxel_map.cpp`）
用点到面法方程 6x6 信息矩阵的条件数判断哪个方向没被观测住（长时间朝天、空旷区、
长走廊）。退化时给法方程加阻尼（等价于更相信 IMU 预测），并周期性打印：

```
[ Degeneracy ] cond 22.6 (min 20.8 / max 26.2), min_eig 88654, weakest: x, 退化帧占比 0.0%, 连续退化 0 帧
```
实测室内平置基线 cond≈20~25；如果某段 cond 冲到 1e3~1e4 以上，说明那段几何退化，
漂移多半发生在那里。

**③ 鲁棒参数集**（`config/mid360_lio_robust.yaml`）

| 参数 | 原值 | 鲁棒值 | 理由 |
|---|---|---|---|
| `lio/voxel_size` | 0.5 | **0.3** | 地图更细，约束更紧 |
| `lio/max_iterations` | 5 | **10** | 高动态下收敛更充分 |
| `preprocess/filter_size_surf` | 0.1 | **0.05** | 保留更多面特征 |
| `uav/gravity_align_en` | false | **true** | 起始姿态/重力对齐，避免起步就倾斜 |
| `robustness/zupt/en` | — | **true** | 悬停/等待不再漂 |
| `robustness/degeneracy/*` | — | **true** | 退化方向不再被弱观测拽偏 |

启动时默认就用鲁棒配置，可显式对比：

```bash
# 基线（原始参数）
bash scripts/run_mid360.sh route_base   config:=mid360_lio.yaml
# 鲁棒（默认）
bash scripts/run_mid360.sh route_robust
# 对比回环误差（看「回环误差（相对路程 %）」那行）
python3 scripts/analyze_run.py --dir map/route_base
python3 scripts/analyze_run.py --dir map/route_robust
```

> 这三个手段治的是「漂移速率」，改变不了「单次递推没有全局约束」这个结构性问题：
> 真要压到 1% 以内还需要回环检测 + 位姿图优化（或用 GNSS / 视觉约束）。
> 若要做回环，把 `pcd_save/interval` 设成 10~20 重跑一次，会按关键帧存盘，
> 配合 `lidar_poses.txt` 就能做 Scan Context 检索 + ICP 校验 + 位姿图优化。

### 4.5 回环检测 + 位姿图优化（离线，Step 3）

这是压长距离漂移的**根本手段**：纯 LIO 是纯递推估计，没有任何全局约束，1 km 跑下来
误差必然累积（实测 6.75%）。回环把"回到过同一个地方"变成一条约束，再对所有关键帧
做一次全局优化，误差会被摊到整条轨迹上。

`scripts/loop_closure.py` 实现整条离线流水线（只依赖 numpy/scipy，不需要 gtsam）：

```
关键帧点云 + lidar_poses.txt
   ↓  ① Scan Context 描述子（20×60 极坐标栅格，归一化占用率 + 高度加权）
   ↓  ② 全对距离矩阵（FFT 加速的循环相关 → 同时得到最优相对偏航）
   ↓  ③ 候选 ICP 精配准（由粗到细 + 双初值：里程计先验 / 同一地点先验）
   ↓     校验：内点率 + RMSE + **序列一致性**（相邻帧也要对得上，抑制自相似假回环）
   ↓  ④ 位姿图优化（Levenberg-Marquardt + Huber，旋转残差乘特征长度统一量纲）
   ↓  ⑤ 按新位姿重投影关键帧点云并合并
optimized_poses.txt + map_optimized.ply
```

**用法**

```bash
# ① 跑图时顺便存关键帧（每 15 帧 ≈ 1.5 s 一个）
KF_INTERVAL=15 bash scripts/run_mid360.sh outdoor_loop

# ② Ctrl-C 存盘后做回环 + 位姿图
python3 scripts/loop_closure.py --dir map/outdoor_loop

# ③ 看结果：optimized_poses.txt 与 map_optimized.ply 都在同一个目录里
CloudCompare map/outdoor_loop/map_optimized.ply
```

也可以手动 `roslaunch ... kf_interval:=15`。关键帧文件名是时间戳，
与 `lidar_poses.txt` 的时间戳自动配对，无需额外对齐。

**自检**（改完参数想验证工具本身是否正常时跑）

```bash
python3 scripts/loop_closure.py --selftest        # 位姿图数学（秒级）
python3 scripts/loop_closure.py --selftest-full   # 完整链路：合成场景+描述子+ICP+PGO
```

实测（合成场景，两圈闭合轨迹、里程计每步 0.2° 偏航偏差）：
识别出 17~22 条真回环（内点 1.00、RMSE 0.05~0.19 m），**首末位姿差 5.19 m → 1.83 m，
"两圈同一地点"偏差 2.15 m → 0.35 m**。

**已知限制 / 调参建议**

| 现象 | 处理 |
|---|---|
| 回环一条都没检出 | 先看日志里的 `SC=` 数值；把 `--sc-thresh` 放宽（0.10 → 0.15），或减小 `--min-gap` |
| 检出但全是假回环 | 打开 `--seq-check 1`（默认开）并收紧 `--icp-max-rmse`（0.15 → 0.10）；重复立面/对称场景本身就有歧义 |
| 真回环被丢弃 | 放宽 `--icp-max-corr`（0.35 → 0.6）与 `--icp-min-inlier`（0.5 → 0.4） |
| 优化后地图变差 | 假回环太多，收紧校验；或调 `--loop-weight`（0.5 让里程计更"硬"） |
| 关键帧太多/太慢 | `--max-kf 150` 限制数量，或跑图时把 `KF_INTERVAL` 调大 |

> 注意：位姿图**修不了尺度误差**，也修不了第一段的累积漂移（没有绝对参考，节点 0 就是基准）。
> 它修的是"闭合处对不上"的那部分——也就是地图开叉、重影的关键来源。

**本场景实测（2026-12-07）**：位姿图数学与 ICP 本身都正常（`--selftest` 通过，闭环残余
1.426 m→0.178 m；用 xy 邻近提供回环假设时，8 圈 1118 m、真 z 漂移 −19.9 m 的数据上
固定真值对 `|dz|` 中位 **3.98→0.78 m**、p90 **7.23→3.44 m**），但**候选检索这一环在本场景不成立**——
Scan Context 无区分度，且 ICP 内点门限会系统性拒掉唯一能纠漂移的长基线回环。
完整数据、失败模式与下一步见 `docs/RESULTS_bag.md` §4A / §4B。

关键帧必须**累积 ±N 帧**再配准：单帧 MID-360 只 2~3k 点，ICP 内点 0.70、RMSE 0.27；
累积 ±10 帧（0.3 m 体素）后内点 1.00、RMSE 0.076。单帧关键帧在室外基本过不了回环判据。

### 4.6 建图过程回放动画（可视化）

```bash
python3 scripts/map_animation.py --dir map/<名字>              # 出 MP4（+可选 GIF）
python3 scripts/map_animation.py --dir map/<名字> --gif         # 额外出 GIF
python3 scripts/map_animation.py --dir map/<名字> --views 3d --frames 200 --fps 18
```

输出 `<目录>/mapping_replay.mp4` 与 `mapping_replay.gif`。**深色主题（仿 rviz）**，
画面是**双视图**（左：俯视 X-Y 按时间上色；右：3D，相机缓慢旋转），逐帧把地图"长出来"：
颜色 = 该点被扫到的时刻
（深蓝=最早，亮黄=最近），红色是当前传感器位置与最近 8 s 的轨迹，左上角实时显示
时间/里程/已揭示点数。

| 参数 | 作用 |
|---|---|
| `--frames` / `--fps` | 总帧数与播放帧率（默认 150 帧 / 15 fps ≈ 10 s） |
| `--voxel` | 动画用点云体素（默认 0.25 m，越小越细/越慢） |
| `--max-points` | 渲染点数上限（默认 22 万） |
| `--views` | `top3d`（默认）/ `top` / `3d` |
| `--source` | `auto`（默认，目录里有逐关键帧 pcd 就用它）/ `keyframes` / `merged` |
| `--rotate` / `--elev` / `--azim` | 3D 相机转多少度（默认 0=固定机位）/ 俯角 / 方位角 |
| `--point-size` / `--kf-voxel` | 点大小 / 关键帧模式下每帧的体素 |
| `--tail` | 传感器尾部轨迹高亮长度（秒） |
| `--frames-dir` | 把逐帧 PNG 留下来（调试/做 PPT 用） |
| `--gif` | 额外输出 GIF（900 px 宽，方便发人） |

**两种数据源**：

| 源 | 条件 | 效果 |
|---|---|---|
| `keyframes`（真实逐帧，推荐） | 目录里有逐关键帧 pcd（`KF_INTERVAL=15` 跑出来的） | 每个关键帧就是当时扫到的那片点云，**严格按真实顺序生长** |
| `merged`（近似） | 只有合并地图（`interval: -1`） | 把每个点归给"离它最近的那一帧位姿"，效果是沿轨迹生长，非真实逐帧 |

```bash
# 真实逐帧 + 纯 3D（固定机位，最容易看出地图在长）
python3 scripts/map_animation.py --dir map/<名字> --views 3d --rotate 0
# 带缓慢旋转的 3D（更有立体感）
python3 scripts/map_animation.py --dir map/<名字> --views 3d --rotate 150
# 俯视 + 3D 双视图
python3 scripts/map_animation.py --dir map/<名字> --views top3d
```

> 踩过的坑（已修）：matplotlib 3.8 里直接改 `scatter._offsets3d` 更新 3D 点**不会生效**
> （内部深度缓存 `_vzs` 长度不一致，静默不重绘），现在改成每帧重建集合；另外相机转动会
> 让整幅画面每帧都变，把"地图生长"完全掩盖，所以默认 `--rotate 0`。

### 4.7 在线回环 + 位姿图（挂在建图旁边跑的后端）

`scripts/loop_closure_node.py` 是一个**独立的 ROS 节点**，建图时同时跑，实时做回环检测与
位姿图优化。它是**松耦合后端**：不改动 FAST-LIVO2 的 EKF，随时可起停，停掉不影响建图。

```bash
# 一键：建图 + 在线回环（结果都落在同一个 map/<名字>/ 里）
LOOP_CLOSURE=1 KF_INTERVAL=15 bash scripts/run_mid360.sh outdoor_loop_v2

# 或单独起（另开终端，先起建图）
rosrun fast_livo loop_closure_node.py _out_dir:=$HOME/fast_livo2_ws/map/outdoor_loop_v2
```

| 订阅 | 用途 |
|---|---|
| `/aft_mapped_to_init` | 前端位姿 |
| `/cloud_registered` | 前端配准后的世界系点云（关键帧来源） |

| 发布 | 用途 |
|---|---|
| `/loop_closure/path` | **修正后的轨迹**（rviz 里和原 `/path` 叠着看） |
| `/loop_closure/odom` | 当前修正位姿 |
| `/loop_closure/loop_markers` | 回环连线（绿色线，一眼看出哪两处被认定为同一地点） |
| `/loop_closure/status` | 一行状态：关键帧数 / 回环数 / PGO 次数 / 首末差 |

产物：`map/<名字>/loop_closure_online.txt`（每个关键帧的**原始位姿 + 优化位姿**、以及回环对）、
`loop_closure_node.log`（每对候选的 `SC / ICP rmse / 内点`，调阈值就看这个）。

内部流程与离线版一致：关键帧（按 `kf_dist` 米或 `kf_time` 秒取）→ Scan Context 描述子 →
全对距离矩阵排序 → ICP 双初值校验 → **序列一致性校验**（用上一对关键帧复核，抑制沿墙滑动的假回环）
→ 位姿图 LM+Huber 优化 → 一轮"按优化后残差剔除离群回环"再重优化。单工作线程串行处理，不抢前端 CPU。

常调参数（`rosrun` 时 `_名:=值`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `kf_dist` / `kf_time` | 3.0 m / 5 s | 关键帧间隔 |
| `min_gap` | 8 | 回环候选的最小关键帧间隔 |
| `search_radius` | 0 | 0=不限制（漂移大时必须 0，只靠描述子） |
| `sc_thresh` | 0.10 | 描述子距离阈值，检不出就放宽到 0.15 |
| `icp_min_inlier` / `icp_max_rmse` | 0.65 / 0.20 | 内点率下限 / RMSE 上限，假回环多就收紧 |
| `seq_check` | 1 | 序列一致性校验开关 |
| `pgo_min_loops` | 1 | 累计多少条新回环触发一次优化 |

> **注意**：这个后端只修正**位姿**（轨迹 + 位姿文件），不会回写前端的 EKF，也不会实时重画点云。
> 想要"点云也被修正"，同时开 `KF_INTERVAL=15` 存关键帧，之后用离线版
> `python3 scripts/loop_closure.py --dir map/<名字>` 按关键帧重投影，得到 `map_optimized.ply`。

> **⚠️ 本场景实测限制（2026-12-07，详见 `docs/RESULTS_bag.md` §4A）**：本仓库的室外场景
> 在水平极坐标栅格上**高度自相似**，Scan Context 无区分度（真回环对排名中位 62/162、
> top-5 命中 0/62）。这意味着 4.5 / 4.7 的默认流水线（SC 提供候选）在本场景检出的"回环"
> 很可能全是假回环——实测把 SC top-5 + ICP 的 316 条回环（真 0 条）喂给 PGO，真回访对
> `dxy` 从 2.01 m **恶化到 19.14 m**。所以：
> 1. 用之前**必须先看 `loop_closure_node.log` 里的回环对**，确认是真回环再采信；
> 2. 想真正用起来，需要换成带 3D 几何校验的候选检索（STD / BTC / ScaLo 类），
>    并让 ICP 判据按"漂移幅"分层（实测跨 10~20 m 漂移的真回环 inlier 仅 0.23，
>    默认门限 0.55 会把它们全拒——而它们才是唯一能纠累积漂移的那批）；
> 3. 更根本的是先降低上游 LIO 漂移（见 4.4），或用 GPS / 已知标靶做绝对参考。

## 5. 相对上游的改动

改动集中在 `src/FAST-LIVO2`：

| 文件 | 改动 | 原因 |
|---|---|---|
| `include/livox_msg_type.h`（新增） | 用宏 `USE_LIVOX_ROS_DRIVER2` 在 `livox_ros_driver2::CustomMsg` 与上游 `livox_ros_driver::CustomMsg` 间切换 | MID-360 只能由 `livox_ros_driver2` 驱动，其 ROS1 消息类型是 `livox_ros_driver2/CustomMsg`；两者字段定义完全一致 |
| `include/preprocess.h`、`include/LIVMapper.h`、`src/preprocess.cpp`、`src/LIVMapper.cpp` | `livox_ros_driver::CustomMsg` → `livox_msg::CustomMsg` | 编译期绑定到正确消息包（雷达回调仍走 `avia_handler`，时间戳处理逻辑不变） |
| `CMakeLists.txt` | ① catkin 组件加入 `livox_ros_driver2`；② 定义 `-DUSE_LIVOX_ROS_DRIVER2`；③ Sophus 链接改为 imported target / `find_library` | ③ 上游硬编码 `set(Sophus_LIBRARIES libSophus.so)`，换个安装方式就链接失败 |
| `package.xml` | 增加 `livox_ros_driver2` 的 build/run 依赖 | 保证 catkin 先编译消息包 |
| `config/mid360_lio.yaml`（新增） | `extrinsic_T=[-0.011,-0.02329,0.04412]`、`scan_line: 4`、`blind: 0.5`、`imu_en: true`、**`img_en: 0`** | 官方 MID-360 标定外参 + 纯 LIO 模式（外参取自 FAST-LIO2 官方 `config/mid360.yaml`） |
| `config/camera_no_cam.yaml`（新增） | 占位相机内参 | `LIVMapper::initializeComponents()` 会无条件调用 `vk::camera_loader::loadFromRosNs("laserMapping", cam)`，缺参数直接抛异常 |
| `launch/mapping_mid360_lio.launch`、`rviz_cfg/mid360_lio.rviz`（新增） | MID-360 启动文件 + 去图像面板的 rviz 配置 | 适配无相机场景 |
| `launch/mapping_mid360_lio.launch`、`src/LIVMapper.cpp`、`include/LIVMapper.h` | 新增 launch 参数 `pcd_dir` → ROS 参数 `pcd_save/pcd_dir`，`LIVMapper` 读入后自动 `mkdir -p`，点云与 `lidar_poses.txt` 都写到该目录；不传则回退 `Log/pcd/` | 上游把输出目录在编译期写死成 `ROOT_DIR + "Log/pcd/"`，多次建图只能互相覆盖。改成运行期参数后，每次运行都能落到 `map/<名字>/` 独立目录 |

### 5.1 驱动 / 构建链路上的坑（2026-11-16 实测修掉）

FAST-LIVO2 本体没问题，真正卡住的是「驱动源码比本机 SDK 新」和「conda 抢了 python」这两类环境问题：

| 文件 | 问题现象 | 修法 |
|---|---|---|
| `scripts/build.sh` | `catkin` 配置阶段报 `ImportError: cannot import name 'Sequence' from 'collections'` | 本机 anaconda 的 python3.11 排在 `PATH` 前面，被 catkin 拿去当解释器（Noetic 只支持 3.8）。脚本开头把含 `conda` 的 `PATH` 项过滤掉，并显式 `-DPYTHON_EXECUTABLE=/usr/bin/python3` |
| `src/livox_ros_driver2/CMakeLists.txt` | 配置阶段掉进 ROS2 分支：`find_package(ament_cmake_auto)` 找不到 | 上游靠 `ROS_EDITION` 环境变量选分支，未设置时 `if(ROS_EDITION STREQUAL "ROS1")` 为假。改成缺省 `ROS1` |
| 同上 | 链接阶段 `没有规则可制作目标 .../Livox-SDK2/build/sdk_core/liblivox_lidar_sdk_static.a` | 上游回退分支写的是 `find_library(VAR liblivox_lidar_sdk_static.a /usr/local/lib)`，`find_library` 第二参数是**库名**不是路径，于是仍指向不存在的文件。改为「有工作空间内 SDK 副本就用它，否则 `NAMES livox_lidar_sdk_static PATHS /usr/local/lib`」 |
| `src/livox_ros_driver2/src/comm/pub_handler.cpp`、`comm.h` | 编译报 `'kLivoxLidarTypeMid360s' is not a member of 'LivoxLidarDeviceType'` | 驱动源码（1.2.7）按 Livox-SDK2 ≥1.4 写，而本机装的是 **1.2.5**（没有该枚举）。用数值常量 `kMid360sDevTypeCompat = 35` 替代符号名，旧/新 SDK 都能编译 |
| `src/livox_ros_driver2/config/MID360_config.json` | 驱动起来后 SDK 报 `Params check failed, all livox lidars config is empty` | 配置里的段名 `"Mid360s"` 只有 SDK ≥1.4 认；本机 1.2.5 只认大写 `"MID360"`。已改段名，并把 `lidar_ip` / `lidar_configs[].ip` 改成本机实测 IP `192.168.1.157` |

> 结论：**不需要升级 Livox-SDK2、也不需要 sudo**，上面几处就地兼容即可。
> 若你更想用新版 SDK：把 Livox-SDK2（≥1.4）源码放到 `src/Livox-SDK2`（与
> `livox_ros_driver2` 同级）并 `mkdir build && cd build && cmake .. && make -j`，
> 驱动会自动优先使用它，届时可把配置段名改回 `Mid360s`。

### 5.2 纯 LIO 模式的存盘降采样（新增）

上游纯 LIO 分支**完全没有降采样**：`savePCD()` 的 `else` 分支直接把"逐帧叠加"的
`pcl_wait_save_intensity` 原样写出。实测静置 13 min 就写出 11.8M 点 / 380 MB，
走场 8 min 写出 19.7M 点 / 632 MB。

本仓库在该分支追加了一份 `all_downsampled_points.pcd`。**注意不能用 `pcl::VoxelGrid`**：

> VoxelGrid 把体素索引算成 `int32`，体素总数超过 2^31 时会打印
> `[pcl::VoxelGrid::applyFilter] Leaf size is too small for the input dataset`，
> 然后**原样返回输入**——降采样文件与原始文件字节完全相同（实测 md5 一致，
> 场景跨度 300+ m、叶子 0.1 m 时格子数约 5.8e9）。

因此改用哈希表做体素去重（`std::unordered_set<int64_t>`，每轴 21 bit 打包索引），
不受场景尺度限制；同一份 19.7M 点的地图，0.1 m 去重后 3,261,558 点、0.2 m 去重后
955,530 点。独立 C++ 小程序与 `scripts/pcd_to_ply.py`（numpy 版）两种实现的点数完全一致。

算法侧关键代码路径（未改动，供核对）：

- `slam_mode_ = (img_en && lidar_en) ? LIVO : imu_en ? ONLY_LIO : ONLY_LO;`
  → `mid360_lio.yaml` 里 `img_en: 0`、`lidar_en: 1`、`imu_en: true` ⇒ **`ONLY_LIO`**
- `sync_packages()` 的 `case ONLY_LIO:` 分支只等待 LiDAR + IMU；
- `stateEstimationAndMapping()` 中 `lio_vio_flg == LIO` ⇒ `handleLIO()`（不触碰任何图像）。

### 5.3 内置 Sophus 的编译兼容性修补

内置的 Sophus 是 2011~2013 年代的代码，直接在新编译器（GCC 9 + Eigen 3.3）下编译会踩到几个老 API 问题，
`thirdparty/Sophus` 里已就地修好（改动都很小，附注释）：

| 位置 | 原写法 | 问题 | 现写法 |
|---|---|---|---|
| `sophus/so2.cpp` | `unit_complex_.real() = 1.;` | libstdc++ 的 C++98 非标准扩展（`std::complex::real()` 返回引用），C++11 起非法 | `unit_complex_ = Complexd(1., 0.);` |
| `sophus/so3.cpp` | `unit_quaternion_._transformVector(xyz)` | Eigen 3.3 起 `QuaternionBase::_transformVector` 是 protected | `unit_quaternion_ * xyz` |
| `sophus/scso3.cpp` | 同上 | 同上（该文件不参与本工作空间编译，顺手修） | `scale * norm_quad * xyz` |
| `sophus/se3.cpp` | `Matrix3d::Zero(3,3)` | 固定尺寸矩阵不需要（也不应用）行列参数重载 | `Matrix3d::Zero()` |
| `sophus/so2.h`、`so3.h` | 直接用 `std::ostream` | 依赖传递包含 | 显式 `#include <ostream>` |
| `sophus/{so2,se2,so3,se3}.cpp` | 直接用 `cos/sin/atan/M_PI/assert` | 依赖传递包含 | 显式 `#include <cmath>`、`<cassert>`，并对 `M_PI` 做兜底定义 |

`scripts/build.sh` 在编译完 Sophus 后会跑一个 **API 冒烟测试**（编译并运行一个用到
`SE3(Matrix3d,Vector3d)` / `inverse` / `operator*` / `rotation_matrix` / `translation` / `exp` / `log` 的小程序），
确保这几个接口在宿主 GCC/Eigen 下确实可用，再进入 `catkin_make`。

## 6. 常见问题

- **没有 `/livox/lidar`**：网卡 IP / 防火墙 / `MID360_config.json` 中 `host_net_info.host_ip` 与主机网卡不一致。
- **驱动日志出现 `Params check failed, all livox lidars config is empty`**：
  `MID360_config.json` 的段名和本机 Livox-SDK2 版本不匹配（1.2.x 只认 `"MID360"`，≥1.4 才认 `"Mid360s"`）。
- **`ping` 得通、驱动也起来了，但日志里没有 `Update lidar ... succ`**：配置里的 `lidar_ip` 不是雷达真实 IP，
  用 3.1 的 ARP 扫描法重新确认真实 IP 后两处一起改。
- **`no module named rostopic` / `roslaunch` 起不来**：conda 的 python3.11 抢了解释器，用
  `bash scripts/run_mid360.sh`（脚本已净化 PATH），或手动先 `export PATH=$(echo $PATH | tr ':' '\n' | grep -v conda | paste -sd:)`。
- **报 `Camera model not correctly specified`**：说明节点私有命名空间 `laserMapping` 下没有相机参数，
  检查 launch 里 `<rosparam file=".../camera_no_cam.yaml" />` 是否写在 `<node>` **内部**（本仓库已写好）。
- **轨迹漂移 / 点云重影**：先确认 `/livox/imu` ≈200 Hz；再调 `blind`（室内 0.2~0.5）、
  `filter_size_surf`（0.1~0.2）、`lio/voxel_size`（0.5）。
- **点云太稠/内存占用高**：把 `preprocess/point_filter_num` 调大（如 2~3），或 `filter_size_surf` 调大。
- **想用彩色点云**：需要相机，属于 `LIVO` 模式（`img_en: 1` + 相机内参/外参标定），本配置默认不做。
- **换回 Livox Avia**：把 `config/mid360_lio.yaml` 的 `lidar_type/scan_line/blind/extrinsic_*` 换成
  `config/avia.yaml` 的值，并注释掉 `CMakeLists.txt` 里的 `-DUSE_LIVOX_ROS_DRIVER2`
  与 catkin 组件里的 `livox_ros_driver2`。

**定位层（§9）常见问题**

- **定位输出 z 一路往下掉 / 飘到几十米**：先看启动日志里 `z_mode` 选了哪个。
  日志出现 `地面网格高低位差 XXX m 超过...自动退回 z_mode=plane` 说明**先验地图自身 z 已经漂了**，
  先验地图不可用，只能在 `plane` 下保证 xy（z 要真修只能重建图）。若地图是起伏地形却选了
  `plane`，把 `z_mode` 显式设为 `ground`。
- **`LOST` 后一直不恢复 / 误差越拖越大**：确认 `recover_after_s > 0`。冻结期**完全跳过配准**
  是设计行为（防止被坏观测拖走），`8 s` 后会自动用 `recover_range_m` 大窗找回；若 LIO 跳变
  幅度超过 `recover_range_m`（默认 12 m），找回会失败并回到冻结——这时只能用 2D Pose 手动介入或 GPS。
- **状态变成 `LIO_BAD`**：LIO 的 roll/pitch 超 `odom_sanity_rp_deg`(35°)，说明上游建图/LIO 已发散，
  不是定位层问题。z 越界只会打软警告（`LIO z 已发散...置信度下降`），xy 仍可用。
- **机器人停了定位还在跳**：`motion_gate`(0.1 m) 会在 IMU 无明显位移时冻结修正；
  `motion_gate_max_still`(10 s) 后仍允许纠偏，避免停车永久不修正。
- **`health=false` 但还在输出位姿**：`/localization/health` 只在 `TRACKING 且 lost=0` 时为 true；
  位姿仍按 `T × T_cb` 输出，但控制器应据此降级/停车。
- **改完参数怎么做回归**：跑 `bash scripts/repro_localization.sh`（仿真用例）或
  `bash scripts/repro_bag.sh <bag> <map_dir>`（真实 bag）；两者都不需要真雷达。

## 7. 参考

- FAST-LIVO2：<https://github.com/hku-mars/FAST-LIVO2>
- MID-360 外参/参数：<https://github.com/hku-mars/FAST_LIO/blob/main/config/mid360.yaml>
- livox_ros_driver2（ROS1）：<https://github.com/Livox-SDK/livox_ros_driver2>

## 8. 实测记录（2026-11-16，本机 MID-360 @ 192.168.1.157）

两次运行的结果已按新目录规范归档在 `map/` 下：

```
map/
├── run1_static_360/    一次"原地转一圈"的验证（all_raw_points.pcd / all_downsampled_points.pcd / lidar_poses.txt / preview_topo.png）
└── run2_walk_462m/     一次 462 m 室外闭合大环的走场（另有 map/ 下两个 PLY 预览）
```

| 项目 | run1（原地） | run2（走场） |
|---|---|---|
| 数据时长 | 773.6 s | 507.2 s |
| 处理帧数 | 7,740 | 5,075 |
| LIO 平均残差 | 0.0142（最大 0.039） | 0.0260（最大 0.121，仅 2 帧 >0.1） |
| 退化帧（有效特征 <50） | 0 | 0 |
| 路程 / 离起点最远 | 18.25 m / 1.30 m | **462.24 m / 149.64 m** |
| 回环误差 | 0.074 m | **1.726 m（相对路程 0.37%）** |
| 原始点云 | 11.8M 点 / 380 MB | 19.7M 点 / 632 MB |
| 0.1 m 体素去重后 | 15,710 | 3,261,558 |

run2 的轨迹是一个约 160 m × 120 m 的闭合大环，纯 LiDAR-惯性在室外走 462 m 后回到起点偏差
1.73 m，属于该配置下的正常水平。若想进一步压漂移，优先动这几个参数：
`lio/voxel_size`（0.5 → 0.3）、`preprocess/filter_size_surf`（0.1 → 0.05）、
`lio/max_iterations`（5 → 10），并确认中途没有剧烈甩动（IMU 饱和会让残差尖峰变多）。

---

## 9. 定位（lidar_localization，与建图分离）

建图（`FAST-LIVO2` / `livox_ros_driver2` / `rpg_vikit`）保持原样不动；定位是独立的新包
`src/lidar_localization/`，只**订阅** LIO 的产物，把实时点云 ICP 对齐到建图存下来的全局地图上，
输出 `map` 系位姿，实时校正 LIO 漂移。

### 9.1 思路与帧

- LIO 已融合 IMU + 雷达，定位层把它当"黑盒里程计"，自己只做**先验地图配准**。
- 帧约定（与 `LIVMapper.cpp` 实际发布一致，勿凭直觉改）：
  - `map`：先验地图系（全局固定），定位节点输出
  - `camera_init`：LIO 世界系，`/cloud_registered` 就在这个系里
  - `aft_mapped`：机体系，LIO 已发布 TF `camera_init -> aft_mapped`
  - 定位节点只发 TF `map -> camera_init`，机体系链路自动补齐：`map -> camera_init -> aft_mapped`
- 核心变换 `T_map_camera_init` 近似常量（两套 LIO 会话原点差 + 漂移），ICP 直接估计它，预测值就是上一帧。
- **相关匹配（`matcher: correlative`，默认）**：3-DOF 平移 + 航向的离散搜索后接点对面精配，
  比单发 ICP 在自相似场景（沿路重复的立柱/立面/行道树）稳得多；`icp` / `open3d` 为可选项。
- **局部子图**：只取当前预测位姿 `local_radius`（默认 60 m）内的地图点参与配准，
  从结构上杜绝"大范围长距离跳变"。

### 9.2 配准与鲁棒性

- **两级配准**：粗（点对点 Umeyama，1.0 m）→ 精（点对面 Gauss-Newton，0.4 m / 30 次）。
- **yaw 搜索（每帧都开）**：粗配准阶段在 ±35° 内以 5° 步长搜航向、取内点率最高者。
  实测单发 Umeyama 在自相似结构上连 2° 航向误差都会掉进伪极小，yaw 搜索能稳定拉回来；
  RViz 2D Pose Estimate 的"位置点对、朝向差二三十度"重定位也靠它。
- **拒跳变**：跟踪时单帧配准结果与上一帧平移 >3 m 或旋转 >30° 判为异常、保持上一帧
  （自相似地图上偶尔会锁到"结构相同、位置错开"的伪极小，靠这层兜底 + LIO 连续驱动）。
  自动重定位还有一层更严的 `max_reloc_jump`（30 m）/ `max_reloc_jump_yaw`（60°）：
  超限就拒绝并冻结 `T`；**手动 2D Pose 不受此限**。
- **3-DOF 卡尔曼门控（`PoseFilter3DOF`）**：配准修正量 `(x, y, yaw)` 走随机游走模型，
  用新息马氏距离门控，避免坏观测把好位姿修坏。门控**拒绝**时不再累加 `lost_count`、
  也不升级为 ±5 m 大窗重定位，而是 `soften()` 放大 P（上限 `P=1.0`）逐帧放宽门限；
  这是自相似场景不被大窗伪解拽走的关键。
- **z 策略 `z_mode`**（本轮重点）：3-DOF 里 z 不是配准自由度，**但打分是 3D 最近邻距离**，
  z 错了 xy/yaw 会一起崩（实测 z 偏 2 m → 配准 yaw 偏 +1.0°、inlier 0.98→0.21）。
  - `auto`（默认）：启动时建地面网格，用两个物理判据选型——地面网格高低位差
    ≤ `ground_spread_max`(30 m) 且派生雷达对地高度 ≤ `sensor_height_max`(5 m) → 选 `ground`，
    否则 `logerr` 说明原因并退回 `plane`。
  - `ground`：机体系高度 = 地面网格高度 + 雷达对地高度，跟随地形起伏（要求先验地图 z 自洽）。
  - `plane`：机体系 z 恒为 `plane_z`，只适合真正平坦的场地（在起伏地形上会线性累积误差）。
  - 实测 `map_1119_yjh_v4`（地面位差 12.4 m）选 `ground`，
    `map/loc_robust_1123_222906`（位差 220 m，图 z 已漂）报错退回 `plane`。
- **LOST 自恢复状态机**：连续 LOST 超过 `lost_freeze_after`(5) 帧 → **冻结 T 并完全跳过配准**
  （冻结期提前 `publish+return`，省 CPU 且不被坏观测拖走）；冻结满 `recover_after_s`(8 s) 后
  自动开一次 `recover_range_m`(12 m) 大窗找回，找回期 `prior_weight=0`、`prefer_init=False`、
  精配只解 xy、yaw 只用小窗（`recover_yaw_range=5°`），最多重试 `recover_max_step` 个周期。
  实测注入 8 m LIO 跳变：改前误差涨到 22 m 不收敛；改后冻结 8.2 s → 自动找回 → 15.1 s 收敛到 <0.5 m。
- **LIO 健康分层（`odom_sanity`）**：roll/pitch 越界（>35°）= 硬失败 → 状态 `LIO_BAD`、`health=false`、
  停止配准；**z 越界（|z|>60 m）只打软警告**，照常配准（实测 LIO z 漂到 −60 m 时 xy 定位误差仍 0.06 m）。
  这样能区分"LIO 坏了"与"定位层坏了"，不会把 xy 仍可用的整段白白判成失败。
- **健康输出**：`/localization/health`（Bool）+ status 里的 `health` 字段，TRACKING 且 lost=0 才为 true，
  供控制器降级/停车。
- **扫描降采样**：实时点云按 0.25 m 体素降采样后再配准，控制 ICP 计算量。

### 9.3 自检（离线，不依赖 ROS）

```bash
bash scripts/selftest_localization.sh                              # 全自检（合成 + 真实地图 + 接线）
python3 src/lidar_localization/scripts/map_localizer.py --self-test
python3 src/lidar_localization/scripts/map_localizer.py --self-test-real \
    map/route_base/all_downsampled_points.pcd
```

合成数据与真实地图（`map/route_base`）在跟踪 0.3 m/7°、重定位 0.5 m/30° 初值下都收敛到 0.00 cm / 0.00°。

### 9.4 在线运行

```bash
# 1) 起 LIO 建图（或回放），让 /cloud_registered 和 /aft_mapped_to_init 有数据
# 2) 起定位，prior_map 指到建图存下来的全局地图
roslaunch lidar_localization localization.launch \
    prior_map:=$PWD/map/route_base/all_downsampled_points.pcd
# 3) RViz 里用「2D Pose Estimate」在 map 上点出车辆当前位置 + 朝向
```

输出：TF `map -> camera_init`、`/localization/pose`（含协方差）、`/localization/aligned_cloud`
（实时点云变换到 map 系）、`/localization/path`（轨迹）、`/prior_map_cloud`（先验地图锁存发布，RViz 灰显）。

### 9.5 里程碑与已知边界

| 里程碑 | 内容 | 状态 |
| --- | --- | --- |
| M1 | 先验地图加载 + KD-tree + 单帧 ICP | ✅ 完成 |
| M2 | 在线跟踪 + RViz 叠加 + yaw 搜索重定位 + 拒跳变 | ✅ 完成 |
| M3 | 相关匹配（3-DOF）+ 局部子图 + 卡尔曼门控 + 运动门控 | ✅ 完成 |
| M4 | z 策略 `z_mode=auto/ground/plane` + LIO 健康分层 + LOST 自恢复 | ✅ 完成 |
| M5 | Scan Context 全局重定位（位置也大偏差时） | ❌ 实测不可用（见下） |
| M6 | 闭环 ATE 评测（真实 bag 回放） | ✅ 完成（`docs/RESULTS_bag.md`） |

**已知边界（重要）**：单帧点云 ICP 在自相似结构（走廊/房间/沿路重复立柱）上有本质局限——
旋转能收敛、平移会锁到"结构相同、位置错开"的伪极小（实测 `route_robust`、`map_1116_yjh4` 的部分
视点平移误差 1~2 m）。这不是 bug，是点云 ICP 的通病。本仓库的应对：
相关匹配（离散搜索不易落局部极小）+ 局部子图（不许远跳）+ 卡尔曼门控（拒绝后只放宽 P，
不升级大窗重定位）+ 时间连续性。

**Scan Context 在本场景不可用的实测依据**（详见 `docs/RESULTS_bag.md` §4A）：室外道路在水平
极坐标栅格上高度自相似（路面/行道树/立面沿路重复），真回环对在 SC 排名中位 62/162、top-5 内
0/62；换 6 种描述子、把点数从 21k 加到 137k 全部失效（top-1 命中 2~4%）。所以
`scan_context_db` 默认留空、`lost_reloc_enable` 默认关闭——**不要因为它"看起来是标准 PA 流水线"就打开**。

### 9.6 仿真模式（无真雷达）

没有真雷达也能把整条链路跑起来：`simulate_lio.py` 会从先验地图里生成一条**虚拟圆轨迹**，
按帧提取"这台雷达能看到"的扫描 + 虚拟里程，发布和真 LIO 完全一样的话题
（`/cloud_registered`、`/aft_mapped_to_init`、`/initialpose`），定位节点原样消费。

```bash
roslaunch lidar_localization sim_localization.launch \
    prior_map:=$PWD/map/route_base/all_downsampled_points.pcd
```

仿真里给 `camera_init` 与 `map` 加了一个固定偏移（默认 20° 航向 + 2,1,0 m 平移），
所以定位节点必须真的通过 ICP 估计出这个偏移，不是恒等变换。RViz 里能看到：

- **灰色**：先验地图；**彩虹**：实时扫描对齐到地图
- **绿色轨迹**：定位输出；**黄色轨迹**：真值（`/sim/ground_truth`，用于对比）
- 两条轨迹越重合，说明定位越准

参数（`sim_localization.launch` 里 `args` 或 `simulate_lio.py --help`）：
`--radius`（圆半径，默认 5 m）、`--n-pose`（帧数）、`--hz`（速率）、
`--offset-yaw/--offset-xyz`（注入的偏移）、`--init-err`（初始位姿注入误差）。

### 9.7 真实回放回归 + bag 回放评测

两条互补的验证路径，**都不需要真雷达**：

**(a) 地图上的仿真回放**（`sim_replay.launch` + `scripts/repro_localization.sh`）：用真实建图
关键帧/轨迹回放，按 `loop / drift / offset / loopoffset / jump` 等用例注入漂移或起始误差，
输出逐帧 ATE CSV。适合改完参数做回归。

```bash
bash scripts/repro_localization.sh              # baseline + render + jump（约 4 分钟）
bash scripts/repro_localization.sh loop         # 完整闭环
bash scripts/repro_localization.sh offset       # 起始故意偏 3m/3°，看绿线收敛
# 只跑一个；可用 z_mode / plane_z 参数对比 plane vs ground
roslaunch lidar_localization sim_replay.launch map_dir:=map/map_1119_yjh_v4 \
    prior_map:=$PWD/map/map_1119_yjh_v4/all_downsampled_points.pcd \
    scan_mode:=render max_frames:=300 z_mode:=plane
```

**(b) 真实 bag 回放 + ATE 评测**（`scripts/repro_bag.sh` + `scripts/eval_bag.py`）：只回放 bag
里的 `/cloud_registered` + `/aft_mapped_to_init`（丢弃原 `/tf`、`/initialpose`），用地图
`lidar_poses.txt` 生成干净初值，对比"原 bag 里的定位 T"与"新定位层"的 ATE。

```bash
# 同会话（z_mode 默认 auto；要对比可加 Z_MODE=plane）
bash scripts/repro_bag.sh loc_robust.bag map/loc_robust_1123_222906 /tmp/bag_new time 2
# 跨会话（用地图第一帧做初值）
INIT_FIRST=1 bash scripts/repro_bag.sh loc_layer.bag4.bag map/map_1119_yjh_v4 /tmp/bag4 spatial 2
```

实测结论见 `docs/RESULTS_bag.md`：同会话有效段（1143 帧 / 114.2 s）位置 **mean 0.09 m、
median 0.035、p95 0.36、max 0.93**、yaw **0.03°**、误差 >1 m **0 帧**；同 `z_mode=ground`
的基线（`761e0d7`）smooth 航向最大 44.03°。**注意**：同会话的"真值"是同一场 LIO 的
`lidar_poses`，不是独立 RTK，所以这组数字是"回归/集成验证通过"，不代表真实场景 0.09 m。
