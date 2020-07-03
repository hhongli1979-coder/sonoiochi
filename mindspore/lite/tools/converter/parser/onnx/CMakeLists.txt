file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/../../proto/onnx/onnx.proto" DESTINATION ${CMAKE_BINARY_DIR}/proto)
file(GLOB ONNX_PROTO "" ${CMAKE_BINARY_DIR}/proto/onnx.proto)
ms_protobuf_generate(ONNX_PROTO_SRCS ONNX_PROTO_HDRS ${ONNX_PROTO})

file(GLOB_RECURSE ONNX_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

add_library(onnx_parser_mid OBJECT
        ${ONNX_SRC_LIST}
        )

add_dependencies(onnx_parser_mid onnx_proto)
target_link_libraries(onnx_parser_mid onnx_proto)
