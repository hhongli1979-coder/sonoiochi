include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../..)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../build)
include_directories("/home/ssd/tools/mslib/flatbuffers_2.0.0_405be7207e0bdbed2ccd773e9dd5170c/include")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../ccsrc/plugin/device/cpu/kernel)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../core)

file(GLOB_RECURSE mindir_lite_srcs
      ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
      ${CMAKE_CURRENT_SOURCE_DIR}/../common/log.cc)

add_library(mindir SHARED ${mindir_lite_srcs})
