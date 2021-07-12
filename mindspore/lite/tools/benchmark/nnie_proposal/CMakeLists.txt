cmake_minimum_required(VERSION 3.14)
project(NNIE_proposal)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_patry/runtime/include/third_party)

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/src COMMON_SRC3)

add_library(nnie_proposal SHARED ${COMMON_SRC3})
add_library(mslite_nnie_proposal SHARED ${COMMON_SRC3})
target_link_libraries(nnie_proposal ${LINK_LOCAT_LIB})
target_link_libraries(mslite_nnie_proposal ${LINK_LOCAT_LIB})
if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    add_custom_command(TARGET nnie_proposal POST_BUILD COMMAND arm-himix200-linux-strip
            ${CMAKE_CURRENT_BINARY_DIR}/libnnie_proposal.so)
    add_custom_command(TARGET nnie_proposal POST_BUILD COMMAND arm-himix200-linux-strip
            ${CMAKE_CURRENT_BINARY_DIR}/libmslite_nnie_proposal.so)
endif()