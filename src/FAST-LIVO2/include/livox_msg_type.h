/*
 * livox_msg_type.h
 *
 * FAST-LIVO2 上游默认使用 livox_ros_driver 的 CustomMsg（Avia/ROS1 老驱动）。
 * 本工作空间的目标平台是 Livox MID-360：它只能由 livox_ros_driver2 驱动，
 * 该驱动在 ROS1 下发布的消息类型是 livox_ros_driver2/CustomMsg。
 *
 * 两个消息的字段定义完全一致（header/timebase/point_num/lidar_id/rsvd/points，
 * 以及 offset_time/x/y/z/reflectivity/tag/line），只是所属包名不同，
 * 因此这里用别名做一层隔离：
 *   - CMake 中检测到 livox_ros_driver2 时定义 USE_LIVOX_ROS_DRIVER2
 *   - 否则回退到上游的 livox_ros_driver（例如换回 Avia 雷达时）
 */
#ifndef LIVOX_MSG_TYPE_H_
#define LIVOX_MSG_TYPE_H_

#ifdef USE_LIVOX_ROS_DRIVER2
#include <livox_ros_driver2/CustomMsg.h>
namespace livox_msg { using CustomMsg = livox_ros_driver2::CustomMsg; }
#else
#include <livox_ros_driver/CustomMsg.h>
namespace livox_msg { using CustomMsg = livox_ros_driver::CustomMsg; }
#endif

#endif  // LIVOX_MSG_TYPE_H_
