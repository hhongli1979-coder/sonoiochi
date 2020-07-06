set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-function")

file(GLOB_RECURSE CONVERTER_COMMON_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "../common/flag_parser.cc"
        "../common/file_utils.cc"
        "../common/storage.cc"
        )

add_library(_converter_common_obj OBJECT ${CONVERTER_COMMON_SRC})
set_target_properties(_converter_common_obj PROPERTIES COMPILE_FLAGS "-Wno-unused-function")

file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "converter.cc"
    "converter_flags.cc"
    "graphdef_transform.cc"
    "anf_transform.cc"
    "optimizer.cc"
)
add_library(_converter_obj OBJECT ${CONVERTER_SRC})

add_subdirectory(parser/caffe)
add_subdirectory(parser/ms)
add_subdirectory(parser/tflite)
add_subdirectory(optimizer)
add_subdirectory(common)

add_executable(converter_lite main.cc
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/utils/misc.cc
        )
target_link_libraries(converter_lite PRIVATE
        _converter_obj
        _converter_common_obj
        converter_common_mid
        tflite_parser_mid
        caffe_parser_mid
        ms_parser_mid
        node_mid
        graph_pass_mid
        fusion_mid
        protobuf
        ${SECUREC_LIBRARY}
        )

