cmake_minimum_required(VERSION 3.14)
project(NNIE_Custom)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
if(${MSLITE_COMPILE_NNIE_DEV}  STREQUAL "hi3516")
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3516_sdk/)
    link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3516_sdk/lib)
elseif(${MSLITE_COMPILE_NNIE_DEV}  STREQUAL "hi3519")
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3519_sdk/)
    link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3519_sdk/lib)
endif()
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include/third_party)


aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/src COMMON_SRC3)

set(LINK_LOCAT_LIB nnie mpi VoiceEngine upvqe dnvqe)

add_library(mslite_nnie SHARED
        ${COMMON_SRC3})
target_link_libraries(mslite_nnie ${LINK_LOCAT_LIB} securec)

if(DEFINED HIMIX_STRIP)
    set(NDK_STRIP ${HIMIX_STRIP})
else()
    set(NDK_STRIP "arm-himix200-linux-strip")
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    add_custom_command(TARGET mslite_nnie POST_BUILD COMMAND ${NDK_STRIP}
            ${CMAKE_CURRENT_BINARY_DIR}/libmslite_nnie.so)
endif()
