set(ANF_SRC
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

file(GLOB_RECURSE OPS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ops/*.cc)

file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "${CMAKE_CURRENT_SOURCE_DIR}/../flag/flag_parser.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../common/file_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc"
#        "${CMAKE_CURRENT_SOURCE_DIR}/anf_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc"
)

add_subdirectory(anf_to_fb)
add_subdirectory(importer)
add_subdirectory(parser/caffe)
add_subdirectory(parser/tflite)
add_subdirectory(optimizer)
add_subdirectory(common)
add_subdirectory(quantizer)

add_executable(converter_lite
        main.cc
        ${CONVERTER_SRC}
        ${ANF_SRC}
        ${OPS_SRC}
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/utils/misc.cc
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/anf_importer/anf_importer.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/anf_importer/import_from_meta_graphT.cc"
        )
target_link_libraries(converter_lite PRIVATE
        converter_common_mid
        anf2fb_min
        tflite_parser_mid
        caffe_parser_mid
        mindspore_importer_mid
        node_mid
        graph_pass_mid
        fusion_mid
        protobuf
        quantizer_mid
        pthread
        mindspore-lite
        ${SECUREC_LIBRARY}
        )

