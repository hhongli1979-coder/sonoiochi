file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "${CMAKE_CURRENT_SOURCE_DIR}/../flag/flag_parser.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../common/file_utils.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc"
)

#add_subdirectory(parser/caffe)
#add_subdirectory(parser/ms)
#add_subdirectory(parser/tflite)
#add_subdirectory(optimizer)
add_subdirectory(common)

add_executable(converter_lite
        main.cc
        ${CONVERTER_SRC}
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/utils/misc.cc
        )
target_link_libraries(converter_lite PRIVATE
        converter_common_mid
#        tflite_parser_mid
#        caffe_parser_mid
#        ms_parser_mid
        node_mid
        graph_pass_mid
        fusion_mid
        protobuf
        ${SECUREC_LIBRARY}
        )

