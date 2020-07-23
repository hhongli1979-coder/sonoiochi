file(GLOB_RECURSE OPS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ops/*.cc)

file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "${CMAKE_CURRENT_SOURCE_DIR}/../flag/flag_parser.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../common/file_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/anf_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc"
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
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src/anf_exporter/anf_exporter.cc"
        )
target_link_libraries(converter_lite PRIVATE
        converter_common_mid
        anf_mid_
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

