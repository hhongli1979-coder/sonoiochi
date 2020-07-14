file(GLOB ONNX_PROTO_SRC "" ${CMAKE_CURRENT_SOURCE_DIR}/../proto/onnx.pb.cc)

add_library(mindspore_importer_mid
        ${ONNX_PROTO_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/mindspore_importer.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/anf_importer/import_from_protobuf.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/ir/tensor.cc
        )