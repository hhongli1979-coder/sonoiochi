cmake_minimum_required(VERSION 3.14)
project (Minnie)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0)
    message(FATAL_ERROR "GCC vesion ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif ()

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../ccsrc)
set(TOP_DIR ${SRC_DIR}/../../)
include_directories(${TOP_DIR})
include_directories(${SRC_DIR})
include_directories(../${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${TOP_DIR}/third_party)
include_directories(${TOP_DIR}/third_party/flatbuffers/include)
include_directories(${CMAKE_BINARY_DIR})

set(CMAKE_VERBOSE_MAKEFILE on)

option(BUILD_SERVER "if build server" on)
option(BUILD_DEVICE "if build device" off)
option(PLATFORM_ARM64 "if build device for arm64" off)
option(PLATFORM_ARM32 "if build device for arm32" off)
option(BUILD_CONVERTER "if build converter" on)
option(ENABLE_FP16 "if build fp16 ops" off)

if (ENABLE_D)
    add_compile_definitions(ENABLE_D)
endif ()

### build proto
if (BUILD_CONVERTER OR BUILD_SERVER)
    ## build onnx proto
    file(GLOB ONNX_PROTO "" ${CMAKE_BINARY_DIR}/proto/onnx.proto)
    ms_protobuf_generate(ONNX_PROTO_SRCS ONNX_PROTO_HDRS ${ONNX_PROTO})
    add_library(onnx_proto STATIC ${ONNX_PROTO_SRCS})
    set_target_properties(onnx_proto PROPERTIES COMPILE_FLAGS "-Wno-unused-variable")
    ## load onnx src
    set(LOAD_ONNX_SRC
            ${SRC_DIR}/utils/load_onnx/anf_converter.cc
            ${SRC_DIR}/utils/load_onnx/anf_model_parser.cc
            )
endif()

### build fbs
#if (BUILD_CONVERTER OR BUILD_DEVICE)
#    # build fbs
#    file(GLOB_RECURSE MINNIE_FBS ${CMAKE_CURRENT_SOURCE_DIR}/../schema/*.fbs)
#    ms_build_flatbuffers("${MINNIE_FBS}" "${MINNIE_FBS}" minnie_fbs "${SRC_DIR}/schema/inner")
#    include_directories(${SRC_DIR}/schema/inner)
#endif()
### build server benchmark

if (ENABLE_FP16)
    add_compile_definitions(ENABLE_FP16)
endif ()

if (BUILD_SERVER)
    if (BUILD_DEVICE)
        message(FATAL_ERROR "Fatal: Cannot build server and device at one time")
    endif()
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ccsrc/tools/lite/benchmark benchmark.out)
endif()
### build converter(onnx.pb --> fb)
if (BUILD_CONVERTER)
    if(BUILD_DEVICE)
        message(FATAL_ERROR "Fatal: Cannot build device and converter at one time")
    endif()
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ccsrc/tools/lite/converter convertor.out)
endif()
### build device.so and device benchmark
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
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a+dotprod+fp16")
        add_compile_definitions(ENABLE_ARM64)
    endif()
    #    include(${SRC_DIR}/../../cmake/utils.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/dependency_securec.cmake)
    add_compile_definitions(BUILD_DEVICE)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lite_anf.cmake)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ccsrc/tools/lite/benchmark benchmark.out)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/test test.out)
endif()
