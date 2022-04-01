include(${TOP_DIR}/mindspore/lite/cmake/merge.cmake)
merge_parser(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/tools/converter/parser/onnx/onnx_op_parser.cc)
file(GLOB_RECURSE ONNX_SRC_LIST ${CMAKE_BINARY_DIR}/tools/converter/parser/onnx/onnx_op_parser.cc)
set_property(SOURCE ${ONNX_SRC_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(onnx_parser_mid OBJECT
        ${ONNX_SRC_LIST}
        )
target_link_libraries(onnx_parser_mid PUBLIC mindspore::opencv_core
  mindspore::flatbuffers
  mindspore::protobuf)
add_dependencies(onnx_parser_mid proto_mid)
add_dependencies(onnx_parser_mid fbs_src)
add_dependencies(onnx_parser_mid fbs_inner_src)
