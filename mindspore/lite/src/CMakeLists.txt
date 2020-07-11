set(LITE_SRC
        ${SRC_DIR}/gvar/typeid_manager.cc
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/ir/meta_tensor.cc
        ${SRC_DIR}/ir/lite/dtype/type_extends.cc
        ${SRC_DIR}/ir/lite/dtype_extends.cc
        ${SRC_DIR}/ir/dtype/container.cc
        ${SRC_DIR}/ir/dtype/number.cc
        ${SRC_DIR}/ir/dtype/type.cc
        ${SRC_DIR}/ir/dtype/empty.cc
        ${SRC_DIR}/ir/dtype/ref.cc
        ${SRC_DIR}/ir/anf.cc
        ${SRC_DIR}/ir/base.cc
        ${SRC_DIR}/ir/dtype.cc
        ${SRC_DIR}/ir/named.cc
        ${SRC_DIR}/ir/value.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/debug/info.cc
        ${SRC_DIR}/debug/trace_base.cc
        ${SRC_DIR}/debug/trace_info.cc
        ${SRC_DIR}/debug/label.cc
        ${SRC_DIR}/operator/ops.cc
        ${SRC_DIR}/operator/lite/ops_extends.cc
        ${SRC_DIR}/pybind_api/export_flags.cc
        ${SRC_DIR}/ir/lite/anf_extends.cc
        ${SRC_DIR}/ir/lite/meta_tensor_extends.cc
        ${SRC_DIR}/ir/lite/named_extends.cc
        ${SRC_DIR}/ir/lite/value_extends.cc
        ${SRC_DIR}/ir/func_graph.cc
        ${SRC_DIR}/ir/manager.cc
        ${SRC_DIR}/ir/primitive_base.cc
        ${SRC_DIR}/ir/scope.cc
        ${SRC_DIR}/utils/any.cc
        ${SRC_DIR}/utils/base_ref.cc
        ${SRC_DIR}/utils/graph_utils.cc
        ${SRC_DIR}/utils/misc.cc
        ${SRC_DIR}/utils/profile.cc
        ${SRC_DIR}/utils/lite/graph_utils_extends.cc
        ${SRC_DIR}/pipeline/static_analysis/dshape.cc
        ${SRC_DIR}/pipeline/lite/static_analysis/abstract_base.cc

        ${CMAKE_CURRENT_SOURCE_DIR}/ops/conv.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/pooling.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/eltwise.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/split.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/fullconnection.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/activation.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/reshape.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ops/fused_batchnorm.cc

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
    set(PASS_SRC )
    set(LITE_SRC
            ${LITE_SRC}
            ${ANF_SRC}
            ${PASS_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/load_anf/load_anf.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/load_anf/primitive_value.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/lite_kernel_runtime.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/train_session.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/train/model_impl.cc
            )
else()
    set(LITE_SRC
            ${LITE_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/lite_session.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/model_impl.cc
            )
endif()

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
endif()

set(LITE_SRC
        ${LITE_SRC}
        ${KERNEL_SRC})

add_library(mindspore-lite SHARED ${LITE_SRC})
target_link_libraries(mindspore-lite ${SECUREC_LIBRARY})

add_subdirectory(backend/arm)

