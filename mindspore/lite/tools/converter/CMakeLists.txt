#set(ANF_SRC
#        ${CCSRC_DIR}/gvar/typeid_manager.cc
#        ${CCSRC_DIR}/gvar/logging_level.cc
#        ${CORE_DIR}/ir/meta_tensor.cc
#        ${CCSRC_DIR}/ir/lite/dtype/type_extends.cc
#        ${CCSRC_DIR}/ir/lite/dtype_extends.cc
#        ${CCSRC_DIR}/ir/dtype/container.cc
#        ${CCSRC_DIR}/ir/dtype/number.cc
#        ${CCSRC_DIR}/ir/dtype/type.cc
#        ${CCSRC_DIR}/ir/dtype/empty.cc
#        ${CCSRC_DIR}/ir/dtype/ref.cc
#        ${CCSRC_DIR}/ir/anf.cc
#        ${CCSRC_DIR}/ir/base.cc
#        ${CCSRC_DIR}/ir/dtype.cc
#        ${CCSRC_DIR}/ir/named.cc
#        ${CCSRC_DIR}/ir/value.cc
#        ${CCSRC_DIR}/utils/log_adapter.cc
#        ${CCSRC_DIR}/debug/info.cc
#        ${CCSRC_DIR}/debug/trace_base.cc
#        ${CCSRC_DIR}/debug/trace_info.cc
#        ${CCSRC_DIR}/debug/label.cc
#        ${CCSRC_DIR}/operator/ops.cc
#        ${CCSRC_DIR}/operator/lite/ops_extends.cc
#        ${CCSRC_DIR}/pybind_api/export_flags.cc
#        ${CCSRC_DIR}/ir/lite/anf_extends.cc
#        ${CCSRC_DIR}/ir/lite/meta_tensor_extends.cc
#        ${CCSRC_DIR}/ir/lite/named_extends.cc
#        ${CCSRC_DIR}/ir/lite/value_extends.cc
#        ${CCSRC_DIR}/ir/func_graph.cc
#        ${CCSRC_DIR}/ir/manager.cc
#        ${CCSRC_DIR}/ir/primitive_base.cc
#        ${CCSRC_DIR}/ir/scope.cc
#        ${CCSRC_DIR}/utils/any.cc
#        ${CCSRC_DIR}/utils/base_ref.cc
#        ${CCSRC_DIR}/utils/graph_utils.cc
#        ${CCSRC_DIR}/utils/misc.cc
#        ${CCSRC_DIR}/utils/profile.cc
#        ${CCSRC_DIR}/utils/lite/graph_utils_extends.cc
#        ${CCSRC_DIR}/pipeline/static_analysis/dshape.cc
#        ${CCSRC_DIR}/pipeline/lite/static_analysis/abstract_base.cc
#)

file(GLOB_RECURSE OPS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ops/*.cc)

file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "${CMAKE_CURRENT_SOURCE_DIR}/../flag/flag_parser.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../common/file_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/anf_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc"
        #"${SRC_DIR}/session/lite/anf_runtime_algorithm_extends.cc"
        #"${SRC_DIR}/session/anf_runtime_algorithm.cc"
        #"${SRC_DIR}/device/kernel_info.cc"
        #"${SRC_DIR}/kernel/kernel_build_info.cc"
        #"${SRC_DIR}/common/trans.cc"
        #"${SRC_DIR}/session/kernel_graph.cc"
        #${SRC_DIR}/common/lite/trans_extends.cc
        #${SRC_DIR}/utils/lite/base_ref_utils.cc
        #${SRC_DIR}/session/lite/anf_runtime_algorithm_extends.cc
        #${SRC_DIR}/session/lite/session_basic_extends.cc
        #${SRC_DIR}/session/session_basic.cc
        #${SRC_DIR}/session/session_factory.cc
        #${SRC_DIR}/device/kernel_runtime.cc
        #${SRC_DIR}/device/lite/kernel_runtime_extends.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ir/tensor.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/node_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/optimizer.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/pass_manager.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/pattern_engine.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/visit.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/common/utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/fusion/matmul_bias_fusion.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/pass/fusion/conv_biasadd_fusion.cc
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
        ${OPS_SRC}
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/anf_importer/anf_importer.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/anf_importer/import_from_meta_graphT.cc"
        )
target_link_libraries(converter_lite PRIVATE
        converter_common_mid
        anf_mid_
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

