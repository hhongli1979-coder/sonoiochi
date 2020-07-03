#set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../)
#set(TOP_DIR ${SRC_DIR}/../../)
#include_directories(${TOP_DIR})
#include_directories(${SRC_DIR})
#include_directories(${TOP_DIR}/third_party)
#include_directories(${TOP_DIR}/third_party/flatbuffers/include)
#include_directories(${CMAKE_BINARY_DIR})

### build proto
## build onnx proto
file(GLOB ONNX_PROTO "" ${CMAKE_BINARY_DIR}/proto/onnx.proto)
ms_protobuf_generate(ONNX_PROTO_SRCS ONNX_PROTO_HDRS ${ONNX_PROTO})
add_library(onnx_proto STATIC ${ONNX_PROTO_SRCS})
set_target_properties(onnx_proto PROPERTIES COMPILE_FLAGS "-Wno-unused-variable")
## load onnx src
set(LOAD_ONNX_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../utils/load_onnx/anf_converter.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../utils/load_onnx/anf_model_parser.cc
        )
add_library(load_onnx_obj_
        ${ONNX_PROTO_SRCS}
        ${LOAD_ONNX_SRCS})

### build fbs
file(GLOB_RECURSE LITE_FBS ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lite/schema/*.fbs)
ms_build_flatbuffers("${LITE_FBS}" "${LITE_FBS}" lite_fbs "${CMAKE_BINARY_DIR}/exporter/schema/inner")

add_executable(msexporter
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/anf_transform.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/exporter.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/exporter_flags.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/file_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/storage.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/utils.cc
        )
target_link_libraries(msexporter load_onnx_obj_ anf2fb_obj_ mindspore mindspore::glog mindspore::protobuf mindspore_gvar ${PYTHON_LIBRARIES})
add_subdirectory(anf_to_fb)
