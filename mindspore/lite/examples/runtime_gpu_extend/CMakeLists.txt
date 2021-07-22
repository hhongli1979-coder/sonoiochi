cmake_minimum_required(VERSION 3.14)
project(RuntimeExtendTutorial)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0)
    message(FATAL_ERROR "GCC version ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif()
set(ANDROID_ABI arm64-v8a)
include("/home/gongdaguo/tmp/ndk/android-ndk-r20b/build/cmake/android.toolchain.cmake")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
set(CMAKE_VERBOSE_MAKEFILE on)

include(../../../../cmake/utils.cmake)
include(../../../../cmake/external_libs/opencl_tmp.cmake)
gene_opencl(${CMAKE_CURRENT_SOURCE_DIR})

include_directories(${CMAKE_BINARY_DIR}/_deps/opencl-headers-src/)
include_directories(${CMAKE_BINARY_DIR}/_deps/opencl-clhpp-src/include)

# Add directory to include search path
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/runtime/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/runtime/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/runtime/include/third_party)

# Add directory to linker search path
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/runtime/lib)
add_compile_definitions(ENABLE_MSLITE)
file(GLOB_RECURSE RUNTIME_REGISTRY_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
#file(GLOB_RECURSE RUNTIME_REGISTRY_SRC ${CMAKE_CURRENT_SOURCE_DIR}/main.cc)
add_executable(runtime_extend_tutorial ${RUNTIME_REGISTRY_SRC})

target_link_libraries(runtime_extend_tutorial
 libmindspore-lite.a)
target_link_libraries(
        runtime_extend_tutorial
        c++_shared
        dl
        log
)
