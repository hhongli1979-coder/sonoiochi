include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/dependency_gtest.cmake)
#test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
set(LITE_DIR ${TOP_DIR}/mindspore/lite)
include_directories(${TEST_DIR})

file(GLOB_RECURSE OPS_SRC ${LITE_DIR}/src/ops/*.cc)

set(TEST_LITE_SRC
        ${OPS_SRC}
        ${LITE_DIR}/common/graph_util.cc
        ${LITE_DIR}/src/backend/arm/opclib/pack.cc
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
    include_directories(${TOP_DIR}/third_party/OpenCL-Headers)
    include_directories(${TOP_DIR}/third_party/OpenCL-CLHPP/include)
    set(OPENCL_RUNTIME_SRC
            ${LITE_DIR}/src/runtime/opencl/opencl_allocator.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_executor.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_runtime.cc
            ${LITE_DIR}/src/runtime/opencl/opencl_wrapper.cc
            )
    set(TEST_LITE_SRC
            ${TEST_LITE_SRC}
            ${OPENCL_RUNTIME_SRC}
            )
endif()

if (SUPPORT_TRAIN)
    set(ANF_SRC
#            ${SRC_DIR}/common/trans.cc
#            ${SRC_DIR}/common/lite/trans_extends.cc
#            ${SRC_DIR}/kernel/kernel_build_info.cc
#            ${SRC_DIR}/utils/lite/base_ref_utils.cc
#            ${SRC_DIR}/session/lite/anf_runtime_algorithm_extends.cc
#            ${SRC_DIR}/session/lite/session_basic_extends.cc
#            ${SRC_DIR}/session/anf_runtime_algorithm.cc
#            ${SRC_DIR}/session/anf_runtime_algorithm.cc
#            ${SRC_DIR}/session/session_basic.cc
#            ${SRC_DIR}/session/kernel_graph.cc
#            ${SRC_DIR}/session/session_factory.cc
#            ${SRC_DIR}/device/kernel_info.cc
#            ${SRC_DIR}/device/kernel_runtime.cc
#            ${SRC_DIR}/device/lite/kernel_runtime_extends.cc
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
        ${LITE_DIR}/src/backend/opencl/utils.cc
        ${LITE_DIR}/src/backend/opencl/kernel/arithmetic.cc
        ${LITE_DIR}/src/backend/opencl/kernel/convolution.cc
        ${LITE_DIR}/src/backend/opencl/kernel/depthwise_conv2d.cc
        ${LITE_DIR}/src/backend/opencl/kernel/pooling2d.cc
        ${LITE_DIR}/src/backend/opencl/kernel/matmul.cc
        ${LITE_DIR}/src/backend/opencl/kernel/softmax.cc
        ${LITE_DIR}/src/backend/opencl/kernel/concat.cc
        ${LITE_DIR}/src/backend/opencl/kernel/conv2d_transpose.cc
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
    file(GLOB_RECURSE TEST_ASSEMBLY_SRC ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/*.s
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm64/*.S)

    set_property(SOURCE ${TEST_ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(TEST_KERNEL_SRC
            ${TEST_KERNEL_SRC}
            ${TEST_ASSEMBLY_SRC}
            )
endif()

if (PLATFORM_ARM32)
    # assembly
    set(GLOB_RECURSE TEST_ASSEMBLY_SRC
            ${LITE_DIR}/src/backend/arm/opclib/assembly/arm32/*.S)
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

file(GLOB_RECURSE TEST_KERNEL_FP32_SRC ${TEST_DIR}/kernel/cpu/arm/fp32/*.cc)

set(TEST_SRC
        ${TEST_LITE_SRC}
        ${TEST_KERNEL_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
        ${TEST_DIR}/kernel/cpu/arm/common/pack_tests.cc
        ${TEST_KERNEL_FP32_SRC}
        ${TEST_DIR}/kernel/cpu/arm/int8/convolution_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/add_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/bias_add_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/deconv_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/arithmetic_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/gatherNd_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/fill_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/rank_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/local_response_norm_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/slice_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/broadcast_to_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/compare_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/stack_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/unstack_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/depth_to_space_fp32_tests.cc
        ${TEST_DIR}/device/cpu/arm/infer_test.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/concat_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/int8/reshape_int8_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/pad_fp32_tests.cc
	${TEST_DIR}/kernel/cpu/arm/fp32/where_fp32_tests.cc
	${TEST_DIR}/kernel/cpu/arm/fp32/sparse_to_dense_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/prelu_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/transpose_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/split_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/squeeze_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/reverse_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/scale_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/resize_bilinear_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/resize_nearest_neighbor_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/batch_to_space_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/crop_fp32_tests.cc
        ${LITE_DIR}/common/file_utils.cc
        ${LITE_DIR}/common/utils.cc
#        ${TEST_DIR}/device/cpu/arm/graph_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/zeroslike_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/expand_Dims_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/shape_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/scatter_nd_fp32_tests.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/unsqueeze_fp32_test.cc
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

if (SUPPORT_GPU)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/device/opencl/opencl_infer_tests.cc
            ${TEST_DIR}/kernel/opencl/arithmetic_tests.cc
            ${TEST_DIR}/kernel/opencl/convolution_tests.cc
            ${TEST_DIR}/kernel/opencl/depthwise_conv2d_tests.cc
            ${TEST_DIR}/kernel/opencl/matmul_tests.cc
            ${TEST_DIR}/kernel/opencl/max_pooling_cl_tests.cc
            ${TEST_DIR}/kernel/opencl/avg_pooling_cl_tests.cc
            ${TEST_DIR}/kernel/opencl/softmax_cl_tests.cc
            ${TEST_DIR}/kernel/opencl/concat_tests.cc
            ${TEST_DIR}/kernel/opencl/conv2d_transpose_tests.cc
            )
endif()

if (ENABLE_FP16)
    set(TEST_SRC
            ${TEST_SRC}
            ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_tests.cc)
endif ()


add_executable(lite-test ${TEST_SRC})
target_link_libraries(lite-test dl anf_mid_ ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
