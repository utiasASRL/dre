cmake_minimum_required(VERSION 3.8)
project(dre)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Optimized by default: an unoptimized build makes the pose-graph solves about 12x slower
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Match lgmath's compilation flags to avoid ABI issues
add_compile_options(-march=native)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)

find_package(std_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Build the vendored Dr-BA library
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/dre/ba ba_build)

install(TARGETS ba
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/dre/ba/include/
  DESTINATION include
)

install(PROGRAMS
  dre/dataset_player.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME dataset_player
)

# Former name of dataset_player
install(PROGRAMS
  dre/dataset_player.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME boreas_player
)

install(DIRECTORY dre/radar_datasets
  DESTINATION lib/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

install(PROGRAMS
  dre/dro/dro_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME dro_node
)

install(PROGRAMS
  dre/raplace/raplace_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME raplace_node
)

install(PROGRAMS
  dre/raplace/registration_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME registration_node
)

install(PROGRAMS
  dre/mode_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME mode_node
)

install(FILES
  dre/dro/dro.py
  dre/dro/dro_motion_models.py
  DESTINATION lib/${PROJECT_NAME}
)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RadarInfo.msg"
  "msg/LocalMapInfo.msg"
  "msg/LoopCandidate.msg"
  "msg/DRLEstimate.msg"
   DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)

install(FILES package.xml
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

add_executable(pogo_node
  dre/pogo/pogo_node.cpp dre/pogo/pose_graph.cpp
)
target_include_directories(pogo_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/dre/pogo
  ${YAML_CPP_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(pogo_node
  ${rclcpp_TARGETS}
  ${nav_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
)
target_link_libraries(pogo_node ${PROJECT_NAME}__rosidl_typesupport_cpp)

# Non-ament CMake packages must be linked explicitly.
if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(pogo_node yaml-cpp::yaml-cpp)
else()
  target_link_libraries(pogo_node yaml-cpp)
endif()

if(TARGET Ceres::ceres)
  target_link_libraries(pogo_node Ceres::ceres)
else()
  target_link_libraries(pogo_node ${CERES_LIBRARIES})
endif()

install(TARGETS pogo_node
  DESTINATION lib/${PROJECT_NAME}
)

add_executable(mapping_node
  dre/ba/mapping_node.cpp
)
target_include_directories(mapping_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/dre/include
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(mapping_node
  ${rclcpp_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${message_filters_TARGETS}
)
target_link_libraries(mapping_node ${PROJECT_NAME}__rosidl_typesupport_cpp ba)

# Link remaining libraries
target_link_libraries(mapping_node
  ${OpenCV_LIBS}
  OpenMP::OpenMP_CXX
)

if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(mapping_node yaml-cpp::yaml-cpp)
else()
  target_link_libraries(mapping_node yaml-cpp)
endif()

install(TARGETS mapping_node DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS
  dre/ba/map_viz_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME map_viz_node
)

# Offline Dr-BA over the outputs DRO/PoGO save with save_ba_inputs
add_executable(dr_ba
  dre/ba/app/dr_ba.cpp
)
target_link_libraries(dr_ba
  ${ament_index_cpp_TARGETS}
)
target_link_libraries(dr_ba ba OpenMP::OpenMP_CXX)
if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(dr_ba yaml-cpp::yaml-cpp)
else()
  target_link_libraries(dr_ba yaml-cpp)
endif()
install(TARGETS dr_ba DESTINATION lib/${PROJECT_NAME})

# Voxel map reader shared by the Python nodes, and the DRTR submap builder
install(FILES
  dre/ba/voxel_map_io.py
  dre/ba/submap_builder.py
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  dre/ba/submap_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME submap_node
)

add_executable(loc_node
  dre/drl/loc_node.cpp
)
target_include_directories(loc_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/dre/include
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(loc_node
  ${rclcpp_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${message_filters_TARGETS}
)
target_link_libraries(loc_node ${PROJECT_NAME}__rosidl_typesupport_cpp ba)

# Link remaining libraries
target_link_libraries(loc_node
  ${OpenCV_LIBS}
  OpenMP::OpenMP_CXX
)

if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(loc_node yaml-cpp::yaml-cpp)
else()
  target_link_libraries(loc_node yaml-cpp)
endif()

install(TARGETS loc_node DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS
  dre/drl/loc_viz_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME loc_viz_node
)

install(PROGRAMS
  dre/drl/initial_pose_selector.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME initial_pose_selector
)


ament_package()
