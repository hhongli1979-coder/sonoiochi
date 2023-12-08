cmake_minimum_required(VERSION 3.14)
project(QuickStartCpp)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0)
    message(FATAL_ERROR "GCC version ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif ()

# Add directory to include search path
include_directories(.)

# Add directory to linker search path
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib)

file(GLOB_RECURSE QUICK_START_CXX ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
add_executable(mslite_llm_demo ${QUICK_START_CXX})

target_link_libraries(
        mslite_llm_demo
        -Wl,--whole-archive mindspore-lite -Wl,--no-whole-archive
        pthread
)
