file(GLOB_RECURSE OPS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/ops/*.cc)

set(LITE_SRC
        ${OPS_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/graph_util.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/backend/arm/opclib/pack.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/allocator.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/runtime_api.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/thread_pool.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/runtime/workspace_pool.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ir/tensor.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/context.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/executor.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_factory.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_registry.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/lite_kernel.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/model.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/populate_parameter.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/scheduler.cc
        )

if (SUPPORT_GPU)
  list(APPEND LITE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/backend/opencl/subgraph_opencl_kernel.cc)
endif()

if (SUPPORT_TRAIN)
    set(ANF_SRC
            ${SRC_DIR}/common/trans.cc
            ${SRC_DIR}/common/lite/trans_extends.cc
            ${SRC_DIR}/utils/lite/base_ref_utils.cc
            ${SRC_DIR}/kernel/kernel_build_info.cc
            ${SRC_DIR}/session/lite/anf_runtime_algorithm_extends.cc
            ${SRC_DIR}/session/lite/session_basic_extends.cc
            ${SRC_DIR}/session/anf_runtime_algorithm.cc
            ${SRC_DIR}/session/anf_runtime_algorithm.cc
            ${SRC_DIR}/session/session_basic.cc
            ${SRC_DIR}/session/kernel_graph.cc
            ${SRC_DIR}/session/session_factory.cc
            ${SRC_DIR}/device/kernel_info.cc
            ${SRC_DIR}/device/kernel_runtime.cc
            ${SRC_DIR}/device/lite/kernel_runtime_extends.cc
            )
    set(PASS_SRC)
    set(LITE_SRC
            ${LITE_SRC}
            ${ANF_SRC}
            ${PASS_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/anf_importer/anf_importer.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/anf_importer/import_from_meta_graph.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/anf_importer/primitive_value.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/lite_kernel_runtime.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/train_session.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/model_impl.cc
            )
else ()
    set(LITE_SRC
            ${LITE_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/lite_session.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/model_impl.cc
            )
endif ()

if (SUPPORT_GPU)
    set(LITE_SRC
            ${LITE_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_allocator.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_allocator.h
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_runtime.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_runtime.h
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_wrapper.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/runtime/opencl/opencl_wrapper.h
            )
endif ()

set(LITE_SRC
        ${LITE_SRC}
        ${KERNEL_SRC})

add_library(mindspore-lite SHARED ${LITE_SRC})
target_link_libraries(mindspore-lite anf_mid ${SECUREC_LIBRARY})

add_subdirectory(backend/arm)

