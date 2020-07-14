include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/dependency_gtest.cmake)
#test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
set(LITE_DIR ${TOP_DIR}/mindspore/lite)
include_directories(${TEST_DIR})

file(GLOB_RECURSE OPS_SRC ${LITE_DIR}/src/ops/*.cc)

set(TEST_LITE_SRC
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
    set(OPENCL_RUNTIME_SRC
            ${LITE_DIR}/src/runtime/opencl/opencl_allocator.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_allocator.h
            ${LITE_DIR}/src/runtime/opencl/opencl_runtime.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_runtime.h
            ${LITE_DIR}/src/runtime/opencl/opencl_wrapper.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_wrapper.h
            )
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
            ${LITE_DIR}/src/anf_importer/anf_importer.cc
            ${LITE_DIR}/src/anf_importer/import_from_meta_graph.cc
            ${LITE_DIR}/src/anf_importer/primitive_value.cc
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
        ${LITE_DIR}/src/backend/opencl/kernel/arithmetic.cc
        ${LITE_DIR}/src/backend/opencl/kernel/depthwise_conv2d.cc
        )

file(GLOB_RECURSE TEST_KERNEL_SRC
        ${LITE_DIR}/src/backend/arm/base/*.cc
        ${LITE_DIR}/src/backend/arm/opclib/*.cc
        ${LITE_DIR}/src/backend/arm/fp32/*.cc
        ${LITE_DIR}/src/backend/arm/int8/*.cc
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
        ${TEST_DIR}/kernel/cpu/arm/fp32/floor_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/pad_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/transpose_fp32_test.cc
#        ${TEST_DIR}/kernel/cpu/arm/fp32/split_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/squeeze_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/squared_difference_fp32_tests.cc
        ${LITE_DIR}/common/file_utils.cc
        ${LITE_DIR}/common/utils.cc
)

if (SUPPORT_TRAIN)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/device/cpu/arm/train_test.cc
            )
else()
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/device/cpu/arm/infer_test.cc
            )
endif()

if (ENABLE_FP16)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_tests.cc)
endif ()


add_executable(lite-test ${TEST_SRC})
target_link_libraries(lite-test dl anf_mid ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
