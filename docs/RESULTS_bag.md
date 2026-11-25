# Bag 回放评测结果（2026-11-25）

> 数据：真实 `loc_layer`/`loc_robust` bag + 先验地图；工具：
> `scripts/repro_bag.sh`（回放）、`scripts/eval_bag.py`（对比原 bag 定位 T 和新定位层）、
> `scripts/bag_init.py`（用地图真值生成干净初值）。
>
> 注意：同会话的“真值”是同一场 LIO 的地图 `lidar_poses`，不是独立 RTK；
> 跨会话更接近真实定位，但 bag4/5 的 LIO 后半程已发散。

## 1. 同会话：`loc_robust.bag` + `map/loc_robust_1123_222906`

同一场 22:29 运行；初值用地图真值 +0.3m；只回放 `/cloud_registered` + `/aft_mapped_to_init`。

| 有效段（1143 帧，LIO |z|≤5、roll/pitch≤25） | 原 bag 里的定位 T | 新定位层（plane+project+守卫） |
|---|---|---|---|
| 位置均值 | 134.84 m | **0.06 m** |
| 中位 / RMSE | 118.84 / 171.92 | 0.02 / 0.15 |
| p95 / max | 296.96 / 304.74 | 0.22 / 0.93 |
| yaw 均值 | 163.33° | **0.03°** |
| T x/y 最大跳变 | 336.57 m | **4.78 m** |
| T 含 z 最大跳变 | 341.76 m | 37.01 m（plane 的 T_z=−LIO.z，LIO z 发散导致） |
| LOST / TRACKING | 原 bag 基本全 LOST | 1320 / 913 |
| inlier 均值 | — | 0.46 |
| z 误差 | 2.62 m | 2.62 m（新图 LIO z 漂移，GT 也带这个漂移） |

**结论**：同会话下新定位层有效段 6cm；原 bag 里的定位 135m；x/y T 跳变从 336m 降到 4.78m。
这是**回归/集成验证通过**，不代表真实场景 6cm。

## 2. 跨会话：`loc_layer.bag4.bag` + `map_1119_yjh_v4`

bag4 是 11/23 的 LIO（默认配置，z/姿态已漂），v4 是 11/19 的另一场图；初值用 v4 第一帧 +0.3m。

| 有效段（1184 帧） | 原 bag 定位 T | 新定位层 |
|---|---|---|
| 位置均值 | 70.10 m | 66.48 m |
| 中位 / RMSE | 59.74 / 90.26 | 54.73 / 87.79 |
| max | 193.20 m | 185.46 m |
| yaw 均值 | 85.49° | 88.39° |
| z 均值 | 3.28 | 1.34 |
| T x/y 最大跳变 | 123.58 m | **1.80 m** |
| LOST / TRACKING | — | 1153 / **0** |
| inlier 均值 | — | 0.06 |

**结论**：跨会话仍全 LOST。原因不是守卫，而是：
- bag4 的 LIO 后半程已发散（z rpy 漂、x/y 炸）；
- 两场起点/结构差异，首帧 ±5m 重定位失败后没有全局找回；
- 守卫把 T 稳住（123m→1.80m），但不会把 66m 变成 6cm。

## 3. 本次算法改进

1. `z_mode=plane`：机体系 z 恒定，屏蔽 LIO z 漂移（同会话前 210s 输出 z≈0）。
2. `project_output_3dof`：pose/marker 水平，TF/扫描保留雷达安装倾角。
3. `max_reloc_jump=30.0`：自动重定位 T 与当前 T 差超过 30m 就拒绝并冻结 T；手动 2D Pose 不受限。
4. `lost_freeze_after=5`：连续 LOST 超过 5 帧冻结 T、不再反复自动重定位。
5. `/localization/health`（Bool）+ status `health`：TRACKING 且 lost=0 才 true，供控制器降级/停车。

## 4. 仍需解决

- **LIO 发散**是根因：两场 bag 后半程都炸；robust 配置没有真正生效（日志无 `[ ZUPT ] enabled`）。
- **跨会话**需要健康 LIO + 起点对齐的第二场数据；当前 bag4/5 不满足。
- **z/地图**：新图本身 z 漂 -12m，plane 锁的是物理平面，GT 的 z 不可信。
- **全局找回**：>5m/跨场仍需 GPS 或可靠的全局描述子。

## 5. 复现

```bash
# 同会话
bash scripts/repro_bag.sh loc_robust.bag map/loc_robust_1123_222906 /tmp/bag_new time 2

# 跨会话（用地图第一帧做初值）
INIT_FIRST=1 bash scripts/repro_bag.sh loc_layer.bag4.bag map/map_1119_yjh_v4 /tmp/bag4 spatial 2
```
