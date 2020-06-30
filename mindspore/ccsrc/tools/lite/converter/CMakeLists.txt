#include_directories(${PYTHON_INCLUDE_DIRS})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-function")

#build flatbuffer
file(GLOB_RECURSE MINNIE_FBS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "../../../../lite/schema/*.fbs"
)
set(MINNIE_FBS_OUT "${CMAKE_BINARY_DIR}/tools/lite/schema/inner")
ms_build_flatbuffers("${MINNIE_FBS}" "${MINNIE_FBS}" minnie_fbs "${MINNIE_FBS_OUT}")
include_directories(${CMAKE_BINARY_DIR})

file(GLOB ONNX_PROTO_SRC "" ${CMAKE_BINARY_DIR}/proto/onnx.proto)
ms_protobuf_generate(CONVERTER_PROTOSRCS CONVERTER_PROTOHDRS ${ONNX_PROTO_SRC})
add_library(convert_onnx_proto STATIC ${CONVERTER_PROTOSRCS})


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

file(GLOB_RECURSE CONVERTER_UTILS_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "../../../utils/load_onnx/anf_converter.cc"
    "../../../utils/load_onnx/anf_model_parser.cc"
    "../../../../lite/src/fb_to_anf/minnie_build_graph.cc"
)

#add_library(_converter_utils_obj OBJECT ${CONVERTER_UTILS_SRC})


add_subdirectory(parser/caffe)
add_subdirectory(parser/anf)
add_subdirectory(optimizer)
add_subdirectory(common)

#list(APPEND SUB_OBJECTS_SRC $<TARGET_OBJECTS:_converter_obj>)
#list(APPEND SUB_OBJECTS_SRC $<TARGET_OBJECTS:_converter_common_obj>)
#list(APPEND SUB_OBJECTS_SRC $<TARGET_OBJECTS:caffe_parser_mid>)
add_executable(converter_lite main.cc ${CONVERTER_UTILS_SRC})
#target_link_libraries(converter_lite _converter_obj _converter_common_obj caffe_parser_mid)
#add_executable(converter _converter_obj _converter_common_obj caffe_parser_mid)
add_dependencies(converter_lite  convert_onnx_proto _converter_obj _converter_common_obj caffe_parser_mid anf_parser_mid converter_common_mid minnie_fbs)
#add_dependencies(converter_lite minnie_fbs convert_onnx_proto _converter_obj _converter_common_obj caffe_parser_mid)
# # add link library

include_directories(../pre_activate)

target_link_libraries(converter_lite PRIVATE
        _converter_obj
        _converter_common_obj
        caffe_parser_mid
        anf_parser_mid
        node_mid
        graph_pass_mid
        fusion_mid
        ${PYTHON_LIB}
        ${SECUREC_LIBRARY}
        mindspore
        mindspore_gvar
        ${PYTHON_LIBRARIES}
        mindspore::protobuf
        converter_common_mid
        mindspore::glog)

# if (USE_GLOG)
#     target_link_libraries(converter PRIVATE mindspore::glog)
# else()
#     if (CMAKE_SYSTEM_NAME MATCHES "Linux")
#         target_link_options(converter PRIVATE -Wl,-init,mindspore_log_init)
#     elseif (CMAKE_SYSTEM_NAME MATCHES "Darwin")
#         set_target_properties(converter PROPERTIES MACOSX_RPATH ON)
#     endif ()
# endif()

#add_subdirectory(parser/caffe)
#add_subdirectory(parser/onnx)

