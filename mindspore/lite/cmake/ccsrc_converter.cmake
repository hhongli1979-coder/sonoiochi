# Compile ccsrc files in converter independently
if(MSLITE_ENABLE_CONVERTER)
    add_definitions(-DPRIMITIVE_WRITEABLE)
    add_definitions(-DUSE_GLOG)
    set(USE_GLOG on)
    if(MSLITE_ENABLE_MODEL_ENCRYPTION AND MSLITE_DEPS_OPENSSL)
        add_compile_definitions(ENABLE_OPENSSL)
    endif()

    if(ENABLE_GPU)
        add_compile_definitions(ENABLE_GPU)
    endif()

    set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
    set(TOOLS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../tools)
    set(CCSRC_SRC
            ${CCSRC_DIR}/backend/common/optimizer/pattern_engine.cc
            ${CCSRC_DIR}/backend/common/optimizer/visitor.cc
            ${CCSRC_DIR}/backend/common/optimizer/graph_optimizer.cc
            ${CCSRC_DIR}/backend/operator/ops_backend_infer_function.cc
            ${CCSRC_DIR}/kernel/kernel.cc
            ${CCSRC_DIR}/kernel/kernel_factory.cc
            ${CCSRC_DIR}/kernel/format_utils.cc
            ${CCSRC_DIR}/utils/convert_utils.cc
            )

    if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
        set(CCSRC_SRC ${CCSRC_SRC}
                ${CCSRC_DIR}/runtime/runtime_conf/runtime_conf.cc
                ${CCSRC_DIR}/kernel/kernel_build_info.cc
                ${CCSRC_DIR}/runtime/device/kernel_info.cc
                ${SRC_DIR}/extendrt/utils/tensor_utils.cc
                )
    endif()

    if(NOT WIN32)
        set(CCSRC_SRC ${CCSRC_SRC}
                ${CCSRC_DIR}/utils/anfalgo.cc
                ${CCSRC_DIR}/utils/utils.cc
                ${CCSRC_DIR}/utils/parallel_context.cc
                )
    endif()

    if(ENABLE_GPU)
        add_compile_definitions(ENABLE_GPU)
    endif()
    set_property(SOURCE ${CCSRC_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
    add_library(ccsrc_src_mid OBJECT ${CCSRC_SRC})
    add_dependencies(ccsrc_src_mid fbs_src fbs_inner_src)
    if(MSLITE_ENABLE_CLOUD_INFERENCE)
        add_dependencies(ccsrc_src_mid mindspore-lite-proto)
    endif()
    target_compile_definitions(ccsrc_src_mid PRIVATE BACKEND_DLL)
    target_compile_definitions(ccsrc_src_mid PRIVATE COMMON_DLL)
endif()
