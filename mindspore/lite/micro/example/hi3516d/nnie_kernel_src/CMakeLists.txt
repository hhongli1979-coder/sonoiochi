cmake_minimum_required(VERSION 3.14)
project(nnie_kernel_sample)
if(NOT DEFINED PKG_PATH)
    message(FATAL_ERROR "PKG_PATH not set")
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    set(CMAKE_SKIP_RPATH TRUE)
    set(CMAKE_SKIP_BUILD_RPATH TRUE)
    set(CMAKE_SKIP_INSTALL_RPATH TRUE)
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fPIC -fPIE -fstack-protector-strong")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fPIE -fstack-protector-strong")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack -s ")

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
