cmake_minimum_required(VERSION 3.14)
project (Lite)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0)
    message(FATAL_ERROR "GCC vesion ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif ()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
set(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(SRC_DIR ${TOP_DIR}/mindspore/ccsrc)
include_directories(${TOP_DIR})
include_directories(${SRC_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${TOP_DIR}/third_party)
include_directories(${TOP_DIR}/third_party/flatbuffers/include)

set(CMAKE_VERBOSE_MAKEFILE on)
add_compile_options(-fPIC)
add_definitions(-DUSE_OPENCL_WRAPPER)
add_definitions(-DCL_HPP_TARGET_OPENCL_VERSION=200)

option(BUILD_DEVICE "if build device" on)
option(SUPPORT_TRAIN "if build for on-device train" off)
option(PLATFORM_ARM64 "if build device for arm64" off)
option(PLATFORM_ARM32 "if build device for arm32" off)
option(BUILD_CONVERTER "if build converter" on)
option(ENABLE_FP16 "if build fp16 ops" off)
option(SUPPORT_GPU "if support gpu" off)

include(${TOP_DIR}/cmake/dependency_securec.cmake)
if (BUILD_DEVICE)
    add_compile_definitions(BUILD_DEVICE)
endif()
if (SUPPORT_TRAIN)
    add_compile_definitions(SUPPORT_TRAIN)
endif()
if (ENABLE_NEON)
    add_compile_definitions(ENABLE_NEON)
endif ()
if (ENABLE_FP16)
    add_compile_definitions(ENABLE_FP16)
endif ()
if (SUPPORT_GPU)
    add_compile_definitions(SUPPORT_GPU)
    include_directories(${TOP_DIR}/third_party/OpenCL-Headers)
    include_directories(${TOP_DIR}/third_party/OpenCL-CLHPP/include)
endif()

if (BUILD_CONVERTER)
    include_directories(${TOP_DIR}/third_party/protobuf/build/include)
    link_directories(${TOP_DIR}/third_party/protobuf/build/lib)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/converter)
endif()

if (BUILD_DEVICE)
    if (PLATFORM_ARM32 OR PLATFORM_ARM64)
        if (NOT DEFINED ENV{ANDROID_NDK})
            message(FATAL_ERROR "env ANDROID_NDK should be setted for ARM compile")
        endif()
        add_compile_definitions(ENABLE_ARM)
    endif()
    if (PLATFORM_ARM32)
        add_definitions(-mfloat-abi=softfp -mfpu=neon)
        add_compile_definitions(ENABLE_ARM32)
    endif()
    if (PLATFORM_ARM64)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8.2-a+dotprod+fp16")
        #set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a+dotprod+fp16")
        add_compile_definitions(ENABLE_ARM64)
    endif()
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src)
#    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tools/benchmark)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/test)
endif()

add_library(anf_mid_ OBJECT
        ${SRC_DIR}/gvar/typeid_manager.cc
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/ir/meta_tensor.cc
        ${SRC_DIR}/ir/lite/dtype/type_extends.cc
        ${SRC_DIR}/ir/lite/dtype_extends.cc
        ${SRC_DIR}/ir/dtype/container.cc
        ${SRC_DIR}/ir/dtype/number.cc
        ${SRC_DIR}/ir/dtype/type.cc
        ${SRC_DIR}/ir/dtype/empty.cc
        ${SRC_DIR}/ir/dtype/ref.cc
        ${SRC_DIR}/ir/anf.cc
        ${SRC_DIR}/ir/base.cc
        ${SRC_DIR}/ir/dtype.cc
        ${SRC_DIR}/ir/named.cc
        ${SRC_DIR}/ir/value.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/debug/info.cc
        ${SRC_DIR}/debug/trace_base.cc
        ${SRC_DIR}/debug/trace_info.cc
        ${SRC_DIR}/debug/label.cc
        ${SRC_DIR}/operator/ops.cc
        ${SRC_DIR}/operator/lite/ops_extends.cc
        ${SRC_DIR}/pybind_api/export_flags.cc
        ${SRC_DIR}/ir/lite/anf_extends.cc
        ${SRC_DIR}/ir/lite/meta_tensor_extends.cc
        ${SRC_DIR}/ir/lite/named_extends.cc
        ${SRC_DIR}/ir/lite/value_extends.cc
        ${SRC_DIR}/ir/func_graph.cc
        ${SRC_DIR}/ir/manager.cc
        ${SRC_DIR}/ir/primitive_base.cc
        ${SRC_DIR}/ir/scope.cc
        ${SRC_DIR}/utils/any.cc
        ${SRC_DIR}/utils/base_ref.cc
        ${SRC_DIR}/utils/graph_utils.cc
        ${SRC_DIR}/utils/misc.cc
        ${SRC_DIR}/utils/profile.cc
        ${SRC_DIR}/utils/lite/graph_utils_extends.cc
        ${SRC_DIR}/pipeline/static_analysis/dshape.cc
        ${SRC_DIR}/pipeline/lite/static_analysis/abstract_base.cc
        )
