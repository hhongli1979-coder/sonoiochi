cmake_minimum_required(VERSION 3.14)
project(oplib)
option(MICRO_CMSIS_X86 "build for CMSIS x86" OFF)
option(ENABLE_ASAN "enable asan" OFF)

set(LITE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../)

string(REPLACE "/mindspore/lite/micro/operator_library" "" MINDSPORE_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
  set(DEBUG_MODE "Debug")
endif()
include(${MINDSPORE_ROOT_DIR}/cmake/utils.cmake)

set(CMAKE_C_FLAGS "${CMAKE_ENABLE_C99} ${CMAKE_C_FLAGS}")
if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
  set(CMAKE_C_FLAGS "-DDebug -g -fvisibility=default ${CMAKE_C_FLAGS}")
else()
  set(CMAKE_C_FLAGS "-fPIC -fPIE -Werror -O3 -fstack-protector-strong -fomit-frame-pointer ${CMAKE_C_FLAGS}")
  set(CMAKE_C_FLAGS_Release "${CMAKE_C_FLAGS_Release} -O3 -ffunction-sections -fdata-sections")
  string(REPLACE "-g" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
endif()

if(ENABLE_ASAN)
  set(CMAKE_C_FLAGS "${CMAKE_CXX_FLAGS} ${OPTION_CXX_FLAGS} -lasan")
endif()

include(${MICRO_CMAKE_PATH}/package_android.cmake)
include(${MICRO_CMAKE_PATH}/package_nnacl.cmake)
include(${MICRO_CMAKE_PATH}/package_cmsis.cmake)
include(${MICRO_CMAKE_PATH}/package_wrapper.cmake)

# generate static library
add_library(oplib STATIC ${NNACL_OPS} ${CMSIS_OPS} ${FILE_SET})
install(TARGETS oplib ARCHIVE DESTINATION ${LIB_PATH})
