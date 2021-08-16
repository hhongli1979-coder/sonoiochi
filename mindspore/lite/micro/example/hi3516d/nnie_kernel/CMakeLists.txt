cmake_minimum_required(VERSION 3.14)
project(nnie_op_sample)

include(${MS_SRC_PATH}/mindspore/cmake/dependency_securec.cmake)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/hi3516_sdk/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/flatbuffers/include)

link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/hi3516_sdk/lib)

set(SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/my_custom.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_interfaces.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_common.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_memory.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_print.c)

add_library(mycustom SHARED ${SRC})
target_link_libraries(mycustom nnie mpi VoiceEngine upvqe dnvqe securec)
