cmake_minimum_required(VERSION 3.14)
project(NNIE_Custom)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3516_sdk/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include/third_party)

link_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/hi3516_sdk/lib)

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/src COMMON_SRC3)

set(LINK_LOCAT_LIB nnie mpi VoiceEngine upvqe dnvqe)

add_library(mslite_nnie SHARED
        ${COMMON_SRC3})
target_link_libraries(mslite_nnie ${LINK_LOCAT_LIB} securec)

if(DEFINEND HIMIX_STRIP)
    set(NDK_STRIP ${HIMIX_STRIP})
else()
    set(NDK_STRIP "arm-himix200-linux-strip")
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    add_custom_command(TARGET mslite_nnie POST_BUILD COMMAND ${NDK_STRIP}
            ${CMAKE_CURRENT_BINARY_DIR}/libmslite_nnie.so)
endif()
