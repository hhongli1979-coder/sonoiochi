file(GLOB FBS_FILES ${TOP_DIR}/mindspore/lite/schema/*.fbs)
ms_build_flatbuffers_lite(FBS_FILES ${TOP_DIR}/mindspore/lite/schema/ fbs_src ${CMAKE_BINARY_DIR}/schema "")
ms_build_flatbuffers_lite(FBS_FILES ${TOP_DIR}/mindspore/lite/schema/ fbs_inner_src ${CMAKE_BINARY_DIR}/schema/inner
        "inner")

include(${TOP_DIR}/mindspore/lite/cmake/merge.cmake)

file(GLOB LITE_PROTO_FILE ""
       ${TOP_DIR}/third_party/proto/caffe/caffe.proto
        ${TOP_DIR}/third_party/proto/onnx/onnx.proto)

ms_protobuf_generate(LITE_PROTO_SRCS LITE_PROTO_HDRS ${LITE_PROTO_FILE})
include_directories(${TOP_DIR}/mindspore/lite)
include_directories(${BUILD_PATH}/mindspore)
include_directories(${TOP_DIR}/mindspore/core)
include_directories(${TOP_DIR}/mindspore/ccsrc/plugin/device/cpu/kernel)
include_directories(${TOP_DIR}/mindspore/ccsrc)
include_directories(${TOP_DIR}/mindspore/core/mindrt/src)
add_library(proto_mid OBJECT ${LITE_PROTO_SRCS})
target_compile_options(proto_mid PRIVATE "-Wno-array-bounds")

add_definitions(-DPRIMITIVE_WRITEABLE)
file(GLOB_RECURSE CONVERTER_SRC
       ${TOP_DIR}/mindspore/lite/tools/optimizer/*.cc)
file(GLOB_RECURSE REMOVE_SRC
       ${TOP_DIR}/mindspore/lite/tools/optimizer/fusion/*.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/graph/*.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/format/*.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/const_fold/*.cc)

remove(CONVERTER_SRC
       ${TOP_DIR}/mindspore/lite/tools/optimizer/common/helper.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/common/pass_manager_extends.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/common/node_pass_extends.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/const_fold/fold_along_infershape.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/const_fold/fold_utils.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/const_fold/fold_with_infershape.cc
       #       ${TOP_DIR}/mindspore/lite/tools/optimizer/common/format_utils.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/common/multiple_pattern_process_pass.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/fisson/multi_conv_split_pass.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/fisson/eliminate_concat_split.cc
       )

remove(CONVERTER_SRC ${REMOVE_SRC})

add_library(converter_src_mid OBJECT
#add_library(converter_src_mid SHARED
       ${TOP_DIR}/mindspore/lite/tools/optimizer/format/to_format_base.cc
       ${TOP_DIR}/mindspore/lite/tools/optimizer/format/to_nchw_format.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/parser/unify_format.cc
       ${TOP_DIR}/mindspore/lite/tools/common/protobuf_utils.cc
       ${TOP_DIR}/mindspore/lite/tools/common/tensor_util.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/parser/parser_utils.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/parser/unused_node_remove_pass.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/parser/inputs_adjust.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/parser/conv1d_inout_adjust.cc
#       ${TOP_DIR}/mindspore/lite/tools/converter/parser/tf_bidirection_gru_cf_fusion.cc
#       ${TOP_DIR}/mindspore/lite/tools/optimizer/fusion/tf_bidirection_gru_fusion.cc
#       ${TOP_DIR}/mindspore/ccsrc/backend/common/optimizer/pattern_engine.cc
       ${TOP_DIR}/mindspore/lite/tools/lite_exporter/fetch_content.cc
       ${TOP_DIR}/mindspore/lite/tools/converter/quantizer/quant_param_holder.cc
       ${TOP_DIR}/mindspore/lite/src/common/ops/anf_utils.cc
       ${CONVERTER_SRC}
)

merge_parser(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/tools/converter/parser/onnx/onnx_op_parser.cc)
file(GLOB_RECURSE ONNX_SRC_LIST ${CMAKE_BINARY_DIR}/tools/converter/parser/onnx/onnx_op_parser.cc)
#remove(ONNX_SRC_LIST ${CMAKE_BINARY_DIR}/tools/converter/parser/onnx/onnx_quantize_linear_adjust.cc)
set_property(SOURCE ${ONNX_SRC_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)

add_library(onnx_parser_mid OBJECT ${ONNX_SRC_LIST}
            ${TOP_DIR}/mindspore/lite/tools/converter/quantizer/quantize_util.cc
            ${TOP_DIR}/mindspore/lite/src/common/file_utils.cc
 	    )
#add_library(onnx_parser_mid SHARED ${ONNX_SRC_LIST})
add_dependencies(onnx_parser_mid proto_mid)
add_dependencies(onnx_parser_mid fbs_src)
add_dependencies(onnx_parser_mid fbs_inner_src)

add_dependencies(onnx_parser_mid converter_src_mid)
add_dependencies(onnx_parser_mid mindspore::glog)

target_link_libraries(onnx_parser_mid converter_src_mid)
target_link_libraries(onnx_parser_mid mindspore::glog)

