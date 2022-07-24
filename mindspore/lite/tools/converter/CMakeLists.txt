add_definitions(-DPRIMITIVE_WRITEABLE)
add_definitions(-DUSE_GLOG)
set(USE_GLOG on)
if(MSLITE_ENABLE_MODEL_ENCRYPTION)
    add_compile_definitions(ENABLE_OPENSSL)
endif()

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
set(TOOLS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

include_directories(${TOP_DIR}/mindspore/ccsrc/plugin/device/cpu/kernel)

file(GLOB CONVERTER_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/config_parser/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/cxx_api/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/import/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/legacy_optimizer/fusion/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/legacy_optimizer/graph/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/registry/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../lite_exporter/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/graph_util.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/meta_graph_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/node_util.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/tensor_util.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/string_util.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/protobuf_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/func_graph_subgraph.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/storage.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/meta_graph_serializer.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/parse_config_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/statistic_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/adapter/acl/plugin/acl_pass_plugin.cc
        ${CCSRC_DIR}/backend/common/optimizer/pattern_engine.cc
        ${CCSRC_DIR}/backend/common/optimizer/visit.cc
        ${CCSRC_DIR}/backend/common/optimizer/optimizer.cc
        ${SRC_DIR}/common/ops/anf_utils.cc
        ${SRC_DIR}/common/ops/ops_def.cc
        ${SRC_DIR}/common/ops/ops_utils.cc
        ${SRC_DIR}/common/quant_utils.cc
        ${SRC_DIR}/common/dynamic_library_loader.cc
        ${SRC_DIR}/common/primitive_t_utils.cc
        ${SRC_DIR}/train/train_populate_parameter.cc
        )
file(GLOB_RECURSE OPTIMIZER_SRC ${TOOLS_DIR}/optimizer/*.cc)
list(APPEND CONVERTER_SRC ${OPTIMIZER_SRC})

if(NOT MSLITE_ENABLE_CLOUD_FUSION_INFERENCE)
    set(CONVERTER_SRC ${CONVERTER_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/adapter/acl/acl_pass.cc)
endif()

if(MSLITE_ENABLE_GRAPH_KERNEL)
    add_compile_definitions(MSLITE_ENABLE_GRAPH_KERNEL)
    file(GLOB_RECURSE GRAPH_KERNEL_SRC
            ${TOOLS_DIR}/graph_kernel/common/*.cc
            ${TOOLS_DIR}/graph_kernel/converter/*.cc
            ${CCSRC_DIR}/common/graph_kernel/core/*.cc
            ${CCSRC_DIR}/common/graph_kernel/expanders/*.cc
            ${CCSRC_DIR}/common/graph_kernel/model/*.cc
            ${CCSRC_DIR}/common/graph_kernel/split_model/*.cc
            ${CCSRC_DIR}/common/graph_kernel/graph_kernel_flags.cc
            ${CCSRC_DIR}/kernel/akg/akg_kernel_json_generator.cc
            ${CCSRC_DIR}/backend/common/pass/getitem_tuple.cc
            )
    set(CONVERTER_SRC
            ${CONVERTER_SRC}
            ${GRAPH_KERNEL_SRC}
            )
endif()

file(GLOB PROTO_FILE ""
        ${TOP_DIR}/third_party/proto/tensorflow/*.proto
        ${TOP_DIR}/third_party/proto/onnx/onnx.proto)
file(GLOB CAFFE_PROTO_FILE "" ${TOP_DIR}/third_party/proto/caffe/caffe.proto)
if(MSLITE_ENABLE_ACL AND MSLITE_ENABLE_ACL_QUANT_PARAM)
    set(PROTO_PATCH_FILE ${TOP_DIR}/third_party/patch/caffe/caffe_proto_acl_quant_param.patch001)
    message("patching caffe.proto < ${PROTO_PATCH_FILE}")
    execute_process(COMMAND ${Patch_EXECUTABLE} -Np1 -i ${PROTO_PATCH_FILE} -d ${TOP_DIR}
            -o ${TOP_DIR}/mindspore/lite/build/caffe.proto
            RESULT_VARIABLE Result)
    if(NOT Result EQUAL "0")
        message(FATAL_ERROR "Failed patch: ${_LF_PATCH_FILE}")
    endif()
    file(GLOB CAFFE_PROTO_FILE "" ${TOP_DIR}/mindspore/lite/build/caffe.proto)
endif()
set(PROTO_FILE ${PROTO_FILE} ${CAFFE_PROTO_FILE})

ms_protobuf_generate(PROTO_SRCS PROTO_HDRS ${PROTO_FILE})

add_library(proto_mid OBJECT ${PROTO_SRCS})
target_compile_options(proto_mid PRIVATE "-Wno-array-bounds")

set(TFLITE_FBS_FILES
        ${TOP_DIR}/third_party/proto/tensorflow/lite/schema.fbs
        )
ms_build_flatbuffers_lite(TFLITE_FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}/parser/tflite/ tflite_fbs_src
        ${CMAKE_BINARY_DIR}/schema "inner")

if((NOT WIN32) AND MSLITE_ENABLE_DPICO_ATC_ADAPTER)
    add_subdirectory(adapter/dpico)
endif()
add_subdirectory(../mindir_exporter mindir_serializer)
add_subdirectory(parser/caffe)
add_subdirectory(parser/tflite)
add_subdirectory(parser/onnx)
add_subdirectory(parser/tf)
if(ENABLE_CONVERT_PYTORCH_MODEL AND NOT WIN32)
    add_subdirectory(parser/pytorch)
endif()

add_subdirectory(quantizer)
add_subdirectory(preprocess)
add_subdirectory(micro/coder)
if(MSLITE_ENABLE_ACL)
    include_directories(${TOP_DIR}/graphengine/inc/external)
    add_compile_definitions(ENABLE_TDTQUE)
endif()

add_subdirectory(${CORE_DIR} mindspore_core)

if(MSLITE_ENABLE_ACL)
    set(MODE_ASCEND_ACL ON)
    include(${TOP_DIR}/cmake/dependency_graphengine.cmake)
    add_subdirectory(adapter/acl)
    link_directories(${ASCEND_CANN_RUNTIME_PATH} ${ASCEND_TOOLKIT_RUNTIME_PATH})
endif()

if(NOT MSLITE_ENABLE_CLOUD_FUSION_INFERENCE)
    set(LITE_SRC ${LITE_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/adapter/acl/acl_pass.cc)
endif()

add_library(converter_src_mid OBJECT ${CONVERTER_SRC})
add_dependencies(converter_src_mid fbs_src fbs_inner_src)
target_compile_definitions(converter_src_mid PRIVATE BACKEND_DLL)

add_library(mindspore_converter SHARED $<TARGET_OBJECTS:converter_src_mid>)
set_target_properties(mindspore_converter PROPERTIES CLEAN_DIRECT_OUTPUT 1)

add_library(mindspore_converter_static STATIC $<TARGET_OBJECTS:converter_src_mid>)
set_target_properties(mindspore_converter_static PROPERTIES OUTPUT_NAME "mindspore_converter")
set_target_properties(mindspore_converter_static PROPERTIES CLEAN_DIRECT_OUTPUT 1)

if((NOT WIN32) AND MSLITE_ENABLE_DPICO_ATC_ADAPTER)
    add_dependencies(mindspore_converter dpico_atc_adapter)
    add_dependencies(mindspore_converter_static dpico_atc_adapter)
endif()

target_link_libraries(mindspore_converter
        -Wl,--whole-archive mindspore-lite_static -Wl,--no-whole-archive
        cast_for_converter_mid
        tflite_parser_mid
        tf_parser_mid
        caffe_parser_mid
        onnx_parser_mid
        quantizer_mid
        proto_mid
        ${SECUREC_LIBRARY}
        mindspore::json
        mindspore_core
        mindspore::glog
        mindspore::protobuf
        preprocess_mid
        coder_mid
        mindir_serializer_mid
        _mindspore_transform_express_ir_obj
        mindir_proto_mid
        )
target_link_libraries(mindspore_converter_static
        cast_for_converter_mid
        tflite_parser_mid
        tf_parser_mid
        caffe_parser_mid
        onnx_parser_mid
        quantizer_mid
        proto_mid
        ${SECUREC_LIBRARY}
        mindspore::json
        mindspore_core
        mindspore::glog
        mindspore::protobuf
        preprocess_mid
        coder_mid
        mindir_serializer_mid
        _mindspore_transform_express_ir_obj
        mindir_proto_mid
        )

if(ENABLE_CONVERT_PYTORCH_MODEL)
    target_link_libraries(mindspore_converter pytorch_parser_mid)
    target_link_libraries(mindspore_converter_static pytorch_parser_mid)
endif()

if(NOT MSVC)
    target_link_libraries(mindspore_converter pthread)
    target_link_libraries(mindspore_converter_static pthread)
endif()

if(NOT WIN32)
    target_link_libraries(mindspore_converter dl)
    target_link_libraries(mindspore_converter_static pthread)
endif()

if(ENABLE_MODEL_OBF)
    target_link_libraries(mindspore_converter ${OBF_LIB_DIR}/libmsdeobfuscator-lite.so)
    target_link_libraries(mindspore_converter_static ${OBF_LIB_DIR}/libmsdeobfuscator-lite.so)
endif()

add_subdirectory(converter_lite)

add_library(mindspore_lite_all SHARED ${SRC_DIR}/runtime/convert/runtime_convert.cc)
target_link_libraries(mindspore_lite_all
        -Wl,--whole-archive ${CMAKE_BINARY_DIR}/src/libmindspore-lite-temp.a -Wl,--no-whole-archive
        -Wl,--whole-archive mindspore_converter_static -Wl,--no-whole-archive)

add_dependencies(mindspore_lite_all mindspore_converter_static)
