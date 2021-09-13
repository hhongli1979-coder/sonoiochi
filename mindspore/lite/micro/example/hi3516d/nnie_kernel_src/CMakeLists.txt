cmake_minimum_required(VERSION 3.14)
project(nnie_kernel_sample)
if(NOT DEFINED PKG_PATH)
    message(FATAL_ERROR "PKG_PATH not set")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/hi3516_sdk/)
include_directories(${PKG_PATH}/tools/codegen/include)
include_directories(${PKG_PATH}/runtime/include)

link_directories(${CMAKE_CURRENT_SOURCE_DIR}/hi3516_sdk/lib)

set(SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_micro.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_interfaces.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_common.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_memory.c
  ${CMAKE_CURRENT_SOURCE_DIR}/nnie_print.c
  ${CMAKE_CURRENT_SOURCE_DIR}/proposal.c)

add_library(micro_nnie SHARED ${SRC})
target_link_libraries(micro_nnie nnie mpi VoiceEngine upvqe dnvqe securec)
