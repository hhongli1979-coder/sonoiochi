file(GLOB_RECURSE _EXPORTER_IR_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

file(GLOB_RECURSE ONNX_PROTO RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "onnx.proto")
message("CMAKE_SOURCE_DIR: ${CMAKE_CURRENT_SOURCE_DIR}")
ms_protobuf_generate(ONNX_PROTO_SRCS ONNX_PROTO_HDRS ${ONNX_PROTO})
list(APPEND _EXPORTER_IR_SRC_FILES ${ONNX_PROTO_SRCS})
add_custom_target(gen_transform_express_ir_proto_src ALL DEPENDS ${ONNX_PROTO_SRCS})

set_property(SOURCE ${_EXPORTER_IR_SRC_FILES} PROPERTY COMPILE_DEFINITIONS
  SUBMODULE_ID=mindspore::SubModuleId::SM_EXPRESS)
add_library(_mindspore_transform_express_ir_obj OBJECT ${_EXPORTER_IR_SRC_FILES})
add_dependencies(_mindspore_transform_express_ir_obj gen_transform_express_ir_proto_src)
