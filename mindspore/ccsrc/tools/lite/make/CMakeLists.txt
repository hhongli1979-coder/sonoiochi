cmake_minimum_required(VERSION 3.14)
project (Minnie)

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 7.3.0)
    message(FATAL_ERROR "GCC vesion ${CMAKE_CXX_COMPILER_VERSION} must not be less than 7.3.0")
endif ()

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../)

option(BUILD_CLOUD "if build cloud" on)
option(BUILD_LITE "if build minnie" off)
option(BUILD_CONVERTER "if build converter" off)

if (BUILD_CLOUD AND BUILD_LITE)
    message(FATAL_ERROR "Fatal: Cannot build cloud and minnie at one time")
endif()

include_directories(${SRC_DIR})

if (BUILD_CONVERTER OR BUILD_CLOUD)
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

if (ENABLE_D)
    add_compile_definitions(ENABLE_D)
endif ()

if (BUILD_CLOUD)
    message("==========================Build cloud inference=========================")
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildCloudIr.cmake)
endif()
