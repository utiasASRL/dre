# ament_target_dependencies() no longer exists in ROS 2 Lyrical (Ubuntu 26.04), but the lgmath
# submodule still calls it. Where ament provides it (Jazzy, Ubuntu 24.04), nothing is defined here.
if(NOT COMMAND ament_target_dependencies)
  function(ament_target_dependencies target)
    foreach(dependency ${ARGN})
      if(dependency STREQUAL "Eigen3")
        target_link_libraries(${target} Eigen3::Eigen)
      else()
        target_link_libraries(${target} ${${dependency}_TARGETS})
      endif()
    endforeach()
  endfunction()
endif()
