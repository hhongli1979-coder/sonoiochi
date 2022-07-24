file(GLOB PROTO_FILE ""
        ${CORE_DIR}/proto/mind_ir.proto
        ${CCSRC_DIR}/utils/*.proto
        )
ms_protobuf_generate(PROTO_SRCS PROTO_HDRS ${PROTO_FILE})
add_library(mindir_proto_mid OBJECT ${PROTO_SRCS})

add_compile_definitions(MINDIR_EXPORT_TENSOR_LAYOUT_CLIP)
add_compile_definitions(COMMON_DLL)

set(MINDIR_EXPORT_DIR ${CCSRC_DIR}/transform/express_ir)
add_subdirectory(${MINDIR_EXPORT_DIR} mindir_exporter)
add_dependencies(_mindspore_transform_express_ir_obj mindir_proto_mid)

add_library(mindir_serializer_mid OBJECT
        ${CMAKE_CURRENT_SOURCE_DIR}/mindir_serializer.cc
        ${CCSRC_DIR}/common/debug/common.cc
        )
add_dependencies(mindir_serializer_mid fbs_src fbs_inner_src)

target_link_libraries(mindir_serializer_mid
        _mindspore_transform_express_ir_obj
        mindir_proto_mid
        )
