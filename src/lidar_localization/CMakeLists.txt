cmake_minimum_required(VERSION 3.0.2)
project(lidar_localization)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS
  scripts/map_localizer.py
  scripts/selftest_map_localizer.py
  scripts/simulate_lio.py
  scripts/simulate_replay.py
  scripts/build_scan_context.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
