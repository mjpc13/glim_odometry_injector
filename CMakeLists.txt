cmake_minimum_required(VERSION 3.8)
project(glim_odometry_injector)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_auto REQUIRED)

find_package(glim REQUIRED)
find_package(GTSAM REQUIRED)
find_package(gtsam_points REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(ament_index_cpp REQUIRED)


# Check if GTSAM_POINTS was compiled with CUDA support
if(gtsam_points_USE_CUDA OR GTSAM_POINTS_USE_CUDA)
  add_definitions(-DGTSAM_POINTS_USE_CUDA)
  message(STATUS "gtsam_points CUDA support enabled")
else()
  message(STATUS "gtsam_points CUDA support NOT enabled")
endif()


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()



ament_auto_find_build_dependencies()

ament_auto_add_library(glim_odometry_injector SHARED
  src/odometry_injector.cpp
)


target_link_libraries(glim_odometry_injector
  glim::glim
)

ament_target_dependencies(glim_odometry_injector rclcpp sensor_msgs nav_msgs ament_index_cpp)

install(
  TARGETS glim_odometry_injector
  EXPORT export_${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
