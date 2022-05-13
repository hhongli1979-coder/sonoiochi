add_definitions(-DPRIMITIVE_WRITEABLE)
add_definitions(-DUSE_GLOG)
set(USE_GLOG on)
if(MSLITE_ENABLE_MODEL_ENCRYPTION)
    add_compile_definitions(ENABLE_OPENSSL)
endif()
set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
set(TOOLS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

set(CCSRC_SRC
        ${CCSRC_DIR}/backend/common/optimizer/pattern_engine.cc
        ${CCSRC_DIR}/backend/common/optimizer/visit.cc
        ${CCSRC_DIR}/backend/common/optimizer/optimizer.cc
        )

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
            ${CCSRC_DIR}/backend/common/optimizer/const_input_to_attr.cc
            )
    set(CCSRC_SRC
            ${CCSRC_SRC}
            ${GRAPH_KERNEL_SRC}
            )
endif()

include_directories(${TOP_DIR}/mindspore/ccsrc/plugin/device/cpu/kernel)

file(GLOB_RECURSE CONVERTER_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/converter.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/anf_transform.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/export_model.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer_manager.cc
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
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/parser_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/tf_bidirection_gru_cf_fusion.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/unused_node_remove_pass.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/conv1d_inout_adjust.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/inputs_adjust.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/parser/unify_format.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/import/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/adapter/acl/acl_pass.cc
        ${SRC_DIR}/common/quant_utils.cc
        ${SRC_DIR}/train/train_populate_parameter.cc
        ${SRC_DIR}/common/primitive_t_utils.cc
        ../optimizer/*.cc
        )

if(MSLITE_ENABLE_RUNTIME_CONVERT)
    set(CONVERTER_SRC ${CONVERTER_SRC} ${SRC_DIR}/common/config_file.cc)
    # 删除${TOOLS_DIR}/converter/quantizer/fse_decoder.cc
    # 删除${TOOLS_DIR}/converter/quantizer/fse_bit_stream.cc
endif()

if((NOT WIN32) AND MSLITE_ENABLE_DPICO_ATC_ADAPTER)
    add_subdirectory(adapter/dpico)
endif()
add_subdirectory(../anf_exporter anf_exporter)
add_subdirectory(../mindir_serializer mindir_serializer)
add_subdirectory(parser/caffe)
add_subdirectory(parser/tflite)
add_subdirectory(parser/onnx)
add_subdirectory(parser/tf)
if(ENABLE_CONVERT_PYTORCH_MODEL AND NOT WIN32)
    add_subdirectory(parser/pytorch)
endif()

add_subdirectory(legacy_optimizer)
add_subdirectory(quantizer)
add_subdirectory(registry)
add_subdirectory(preprocess)
add_subdirectory(config_parser)
add_subdirectory(micro/coder)
if(NOT ENABLE_CLOUD_AND_LITE)
    add_subdirectory(${CORE_DIR} mindspore_core)
endif()

if(MSLITE_ENABLE_ACL)
    set(MODE_ASCEND_ACL ON)
    include_directories(${TOP_DIR}/graphengine/inc/external)
    if(NOT ENABLE_CLOUD_AND_LITE)
        include(${TOP_DIR}/cmake/dependency_graphengine.cmake)
    endif()
    add_subdirectory(adapter/acl)
    link_directories(${ASCEND_RUNTIME_PATH} ${ASCEND_TOOLKIT_RUNTIME_PATH} ${ASCEND_CANN_RUNTIME_PATH})
endif()

file(GLOB PROTO_FILE ""
        ${TOP_DIR}/third_party/proto/caffe/caffe.proto
        ${TOP_DIR}/third_party/proto/tensorflow/*.proto
        ${TOP_DIR}/third_party/proto/onnx/onnx.proto)

ms_protobuf_generate(PROTO_SRCS PROTO_HDRS ${PROTO_FILE})

add_library(proto_mid OBJECT ${PROTO_SRCS})
target_compile_options(proto_mid PRIVATE "-Wno-array-bounds")
target_compile_options(core_proto_obj PRIVATE "-Wno-array-bounds")

set(TFLITE_FBS_FILES
        ${TOP_DIR}/third_party/proto/tensorflow/lite/schema.fbs
        )
ms_build_flatbuffers_lite(TFLITE_FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}/parser/tflite/ tflite_fbs_src
        ${CMAKE_BINARY_DIR}/schema "inner")

set_property(SOURCE ${CONVERTER_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
set_property(SOURCE ${CCSRC_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)

add_library(converter_src_mid OBJECT ${CONVERTER_SRC})
add_dependencies(converter_src_mid fbs_src fbs_inner_src)

add_library(ccsrc_src_mid OBJECT ${CCSRC_SRC})
add_dependencies(ccsrc_src_mid fbs_src fbs_inner_src)
target_compile_definitions(ccsrc_src_mid PRIVATE BACKEND_DLL)
target_compile_definitions(converter_src_mid PRIVATE BACKEND_DLL)

add_executable(converter_lite
        main.cc
        )
add_dependencies(converter_lite fbs_src fbs_inner_src)
if(NOT ENABLE_CLOUD_AND_LITE)
    add_dependencies(converter_lite nnacl_mid)
endif()
if((NOT WIN32) AND MSLITE_ENABLE_DPICO_ATC_ADAPTER)
    add_dependencies(converter_lite dpico_atc_adapter)
endif()

if(MSLITE_GPU_BACKEND STREQUAL opencl)
    include_directories(${SRC_DIR}/runtime/kernel/opencl)
    target_link_libraries(converter_lite PRIVATE opencl_kernel_mid)
endif()

if(MSLITE_ENABLE_FP16)
    target_link_libraries(converter_lite PRIVATE
        nnacl_fp16_mid
        )
endif()

message(STATUS "[SSD]" $<TARGET_OBJECTS:lite_src_mid>)

target_link_libraries(converter_lite PRIVATE
        ccsrc_src_mid
        converter_src_mid
        lite_src_mid
        cpu_ops_mid
        nnacl_mid
        cpu_kernel_mid
        cast_for_converter_mid
        tflite_parser_mid
        tf_parser_mid
        caffe_parser_mid
        onnx_parser_mid
        anf_exporter_mid
        graph_pass_mid
        fusion_mid
        quantizer_mid
        proto_mid
        ${SECUREC_LIBRARY}
        mindspore::json
        mindspore_core
        mslite_converter_plugin
        mindspore::glog
        mindspore::protobuf
        preprocess_mid
        config_parser_mid
        coder_mid
        mindir_serializer_mid
        )

if(SUPPORT_TRAIN)
    target_link_libraries(converter_lite PRIVATE train_cpu_kernel_mid)
endif()

if(ENABLE_CONVERT_PYTORCH_MODEL)
    target_link_libraries(converter_lite PRIVATE pytorch_parser_mid)
endif()

if(NOT ENABLE_CLOUD_AND_LITE)
    target_link_libraries(converter_lite PRIVATE
            ccsrc_debug_common_mid_
            mindir_proto_mid
            _mindspore_transform_express_ir_obj)
endif()
if(MSLITE_ENABLE_ACL)
    target_link_libraries(converter_lite PRIVATE
            lite_acl_mid
            ascend_kernel_mid)
endif()

if(NOT MSVC)
    target_link_libraries(converter_lite PRIVATE pthread)
endif()

if(NOT WIN32)
    target_link_libraries(converter_lite PRIVATE dl)
endif()

if(ENABLE_MODEL_OBF)
    target_link_libraries(converter_lite PRIVATE
            ${OBF_LIB_DIR}/libmsdeobfuscator-lite.so)
endif()
