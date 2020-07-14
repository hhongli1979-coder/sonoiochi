include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/dependency_gtest.cmake)
#test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
set(LITE_DIR ${TOP_DIR}/mindspore/lite)
include_directories(${TEST_DIR})

file(GLOB_RECURSE OPS_SRC ${LITE_DIR}/src/ops/*.cc)

set(OPENCL_RUNTIME_SRC
    ${LITE_DIR}/src/runtime/opencl/opencl_allocator.cc
    ${LITE_DIR}/src/runtime/opencl/opencl_allocator.h
    ${LITE_DIR}/src/runtime/opencl/opencl_runtime.cc
    ${LITE_DIR}/src/runtime/opencl/opencl_runtime.h
    ${LITE_DIR}/src/runtime/opencl/opencl_wrapper.cc
    ${LITE_DIR}/src/runtime/opencl/opencl_wrapper.h
    )

set(TEST_LITE_SRC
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

        ${OPS_SRC}

        ${LITE_DIR}/src/runtime/allocator.cc
        ${LITE_DIR}/src/runtime/runtime_api.cc
        ${LITE_DIR}/src/runtime/thread_pool.cc
        ${LITE_DIR}/src/runtime/workspace_pool.cc
        ${LITE_DIR}/src/ir/tensor.cc
        ${LITE_DIR}/src/context.cc
        ${LITE_DIR}/src/executor.cc
        ${LITE_DIR}/src/kernel_factory.cc
        ${LITE_DIR}/src/kernel_registry.cc
        ${LITE_DIR}/src/lite_kernel.cc
        ${LITE_DIR}/src/lite_session.cc
        ${LITE_DIR}/src/model.cc
        ${LITE_DIR}/src/model_impl.cc
        ${LITE_DIR}/src/populate_parameter.cc
        ${LITE_DIR}/src/scheduler.cc
        )

if (SUPPORT_GPU)
    set(TEST_LITE_SRC
            ${TEST_LITE_SRC}
            ${OPENCL_RUNTIME_SRC}
            )
endif()

if (SUPPORT_TRAIN)
    set(ANF_SRC
            ${SRC_DIR}/common/trans.cc
            ${SRC_DIR}/common/lite/trans_extends.cc
            ${SRC_DIR}/kernel/kernel_build_info.cc
            ${SRC_DIR}/utils/lite/base_ref_utils.cc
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
    set(TEST_LITE_SRC
            ${TEST_LITE_SRC}
            ${ANF_SRC}
            ${PASS_SRC}
            ${LITE_DIR}/src/load_anf/load_anf.cc
            ${LITE_DIR}/src/load_anf/primitive_value.cc
            ${LITE_DIR}/src/train/lite_kernel_runtime.cc
            ${LITE_DIR}/src/train/train_session.cc
            ${LITE_DIR}/src/train/model_impl.cc
            )
else()
    set(TEST_LITE_SRC
            ${TEST_LITE_SRC}
            ${LITE_DIR}/src/lite_session.cc
            )
endif()

set(TEST_OPENCL_KERNEL_SRC
        ${LITE_DIR}/src/backend/opencl/subgraph_opencl_kernel.cc
        ${LITE_DIR}/src/backend/opencl/fp32/arithmetic.cc
        )

set(TEST_KERNEL_SRC
        ${LITE_DIR}/src/backend/arm/base/common.cc
        ${LITE_DIR}/src/backend/arm/base/layout_transform.cc
        ${LITE_DIR}/src/backend/arm/base/convolution_base.cc
        ${LITE_DIR}/src/backend/arm/fp32/convolution.cc
        ${LITE_DIR}/src/backend/arm/fp32/convolution_3x3.cc
        ${LITE_DIR}/src/backend/arm/fp32/convolution_1x1.cc
        ${LITE_DIR}/src/backend/arm/fp32/convolution_winograd.cc
        ${LITE_DIR}/src/backend/arm/fp32/fullconnection.cc
        ${LITE_DIR}/src/backend/arm/fp32/bias.cc
        ${LITE_DIR}/src/backend/arm/fp32/concat.cc
        ${LITE_DIR}/src/backend/arm/fp32/tile.cc
        ${LITE_DIR}/src/backend/arm/fp32/topk.cc
        ${LITE_DIR}/src/backend/arm/fp32/ceil.cc
        ${LITE_DIR}/src/backend/arm/fp32/matmul.cc
        ${LITE_DIR}/src/backend/arm/fp32/reshape.cc
        ${LITE_DIR}/src/backend/arm/fp32/pooling.cc
        ${LITE_DIR}/src/backend/arm/fp32/activation.cc
        ${LITE_DIR}/src/backend/arm/fp32/nchw2nhwc.cc
        ${LITE_DIR}/src/backend/arm/fp32/nhwc2nchw.cc
        ${LITE_DIR}/src/backend/arm/fp32/reduce.cc
        ${LITE_DIR}/src/backend/arm/fp32/softmax.cc
        ${LITE_DIR}/src/backend/arm/fp32/convolution_depthwise.cc
        ${LITE_DIR}/src/backend/arm/fp32/fused_batchnorm.cc
        ${LITE_DIR}/src/backend/arm/fp32/arithmetic.cc
        ${LITE_DIR}/src/backend/arm/fp32/arithmetic_self.cc
        ${LITE_DIR}/src/backend/arm/fp32/power.cc
        ${LITE_DIR}/src/backend/arm/fp32/expandDims.cc
        ${LITE_DIR}/src/backend/arm/fp32/argminmax.cc
        ${LITE_DIR}/src/backend/arm/fp32/cast.cc
        ${LITE_DIR}/src/backend/arm/fp32/range.cc
        ${LITE_DIR}/src/backend/arm/fp32/rank.cc
        ${LITE_DIR}/src/backend/arm/fp32/fill.cc
        ${LITE_DIR}/src/backend/arm/fp32/local_response_norm.cc
        ${LITE_DIR}/src/backend/arm/fp32/floor.cc
        ${LITE_DIR}/src/backend/arm/fp32/gather.cc
        ${LITE_DIR}/src/backend/arm/fp32/pad.cc
        ${LITE_DIR}/src/backend/arm/fp32/slice.cc
        ${LITE_DIR}/src/backend/arm/fp32/broadcast_to.cc
        ${LITE_DIR}/src/backend/arm/opclib/arithmetic_common.cc
        ${LITE_DIR}/src/backend/arm/opclib/pack.cc
        ${LITE_DIR}/src/backend/arm/opclib/reshape.cc
        ${LITE_DIR}/src/backend/arm/opclib/concat.cc
        ${LITE_DIR}/src/backend/arm/opclib/tile.cc
        ${LITE_DIR}/src/backend/arm/opclib/topk.cc
        ${LITE_DIR}/src/backend/arm/opclib/ceil.cc
        ${LITE_DIR}/src/backend/arm/opclib/pooling.cc
        ${LITE_DIR}/src/backend/arm/opclib/softmax.cc
        ${LITE_DIR}/src/backend/arm/opclib/nchw2nhwc.cc
        ${LITE_DIR}/src/backend/arm/opclib/nhwc2nchw.cc
        ${LITE_DIR}/src/backend/arm/opclib/fused_batchnorm.cc
        ${LITE_DIR}/src/backend/arm/opclib/winograd_utils.cc
        ${LITE_DIR}/src/backend/arm/opclib/strassen_matmul.cc
        ${LITE_DIR}/src/backend/arm/opclib/winograd_transform.cc
        ${LITE_DIR}/src/backend/arm/opclib/conv.cc
        ${LITE_DIR}/src/backend/arm/opclib/conv_depthwise.cc
        ${LITE_DIR}/src/backend/arm/opclib/arithmetic.cc
        ${LITE_DIR}/src/backend/arm/opclib/fullconnection.cc
        ${LITE_DIR}/src/backend/arm/opclib/quantization/quantize.cc
        ${LITE_DIR}/src/backend/arm/opclib/reduce.cc
        ${LITE_DIR}/src/backend/arm/opclib/expandDims.cc
        ${LITE_DIR}/src/backend/arm/opclib/arithmetic_self.cc
        ${LITE_DIR}/src/backend/arm/opclib/arg_min_max.cc
        ${LITE_DIR}/src/backend/arm/opclib/cast.cc
        ${LITE_DIR}/src/backend/arm/opclib/common_func.cc
        ${LITE_DIR}/src/backend/arm/opclib/range.cc
        ${LITE_DIR}/src/backend/arm/opclib/rank.cc
        ${LITE_DIR}/src/backend/arm/opclib/fill.cc
        ${LITE_DIR}/src/backend/arm/opclib/local_response_norm.cc
        ${LITE_DIR}/src/backend/arm/opclib/gather.cc
        ${LITE_DIR}/src/backend/arm/opclib/slice.cc
        ${LITE_DIR}/src/backend/arm/opclib/broadcast_to.cc
        ${LITE_DIR}/src/backend/arm/int8/convolution_int8.cc
        ${LITE_DIR}/src/backend/arm/int8/convolution_3x3_int8.cc
        ${LITE_DIR}/src/backend/arm/int8/concat_int8.cc
        ${LITE_DIR}/src/backend/arm/opclib/floor.cc
        ${LITE_DIR}/src/backend/arm/opclib/pad.cc
        )

if (SUPPORT_GPU)
    set(TEST_KERNEL_SRC
            ${TEST_KERNEL_SRC}
            ${TEST_OPENCL_KERNEL_SRC}
            )
endif()

if (PLATFORM_ARM64)
    # assembly
    set(TEST_ASSEMBLY_SRC
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/matrix_add.S
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/IndirectGemmFp32_8x8.s
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/IndirectGemmFp16_16x8.s
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${TEST_ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(TEST_KERNEL_SRC
            ${TEST_KERNEL_SRC}
            ${TEST_ASSEMBLY_SRC}
            )
endif()

if (PLATFORM_ARM32)
    # assembly
    set(TEST_ASSEMBLY_SRC
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm32/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${TEST_ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(TEST_KERNEL_SRC
            ${TEST_KERNEL_SRC}
            ${TEST_ASSEMBLY_SRC}
            )
endif()

if (ENABLE_FP16)
    set(TEST_KERNEL_SRC
            ${TEST_KERNEL_SRC}
            ${LITE_DIR}/src/backend/arm/fp16/convolution_fp16.cc
            ${LITE_DIR}/src/backend/arm/fp16/convolution_3x3_fp16.cc
            )
endif ()

set(TEST_SRC
        ${TEST_LITE_SRC}
        ${TEST_KERNEL_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
#        ${TEST_DIR}/device/opencl/opencl_runtime_tests.cc
#        ${TEST_DIR}/device/cpu/arm/graph_test.cc
        ${TEST_DIR}/kernel/cpu/arm/common/pack_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fullconnection_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/bias_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/reduce_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/pooling_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/data_trans_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/softmax_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/tile_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/topk_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/activation_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_depthwise_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fused_batchnorm_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/reduce_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/mat_add_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/range_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/strassen_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arg_min_max_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arithmetic_self_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/concat_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/ceil_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/convolution_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arithmetic_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fill_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/rank_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/local_response_norm_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/slice_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/broadcast_to_fp32_tests.cc
        ${TEST_DIR}/device/cpu/arm/infer_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/floor_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/gather_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/pad_fp32_tests.cc
        ${TEST_DIR}../../../../mindspore/ccsrc/tools/lite/common/utils.cc
        ${LITE_DIR}/common/file_utils.cc
)

if (SUPPORT_TRAIN)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/device/cpu/arm/train_test.cc
            )
endif()

if (ENABLE_FP16)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_tests.cc)
endif ()


add_executable(lite-test ${TEST_SRC})
target_link_libraries(lite-test dl ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
