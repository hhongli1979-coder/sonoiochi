cmake_minimum_required(VERSION 3.14)
project(nnie_kernel_sample)

include(${MS_SRC_PATH}/cmake/dependency_securec.cmake)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/hi3516_sdk/)

link_directories(${CMAKE_CURRENT_SOURCE_DIR}/hi3516_sdk/lib)

set(SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_micro.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_interfaces.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_common.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_memory.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_print.c)

add_library(nniemicro SHARED ${SRC})
target_link_libraries(nniemicro nnie mpi VoiceEngine upvqe dnvqe securec)
