include(${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/dependency_gtest.cmake)
#test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
set(LITE_DIR ${TOP_DIR}/mindspore/lite)
include_directories(${TEST_DIR})
include_directories(${LITE_DIR}/tools)
include_directories(${LITE_DIR}/lite)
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
        ${LITE_DIR}/tools/flag/flag_parser.cc
        ${LITE_DIR}/common/file_utils.cc
        ${LITE_DIR}/common/utils.cc
        ${LITE_DIR}/tools/benchmark/benchmark.cc
        ${LITE_DIR}/test/benchmark_test.cc
        )

if (BUILD_CONVERTER)
    set(TEST_LITE_SRC
            ${TEST_LITE_SRC}
            ${LITE_DIR}/tools/converter/optimizer.cc
            ${LITE_DIR}/src/anf_importer/anf_importer.cc
            ${LITE_DIR}/src/anf_importer/import_from_meta_graphT.cc
            ${LITE_DIR}/src/anf_exporter/anf_exporter.cc
            ${LITE_DIR}/tools/converter/graphdef_transform.cc
            ${LITE_DIR}/tools/converter/converter_flags.cc
            ${LITE_DIR}/tools/converter/converter.cc
            ${LITE_DIR}/test/converter_test.cc
            )
endif()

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

file(GLOB_RECURSE KERNEL_OP_SRC
    ${LITE_DIR}/src/backend/arm/base/*.cc
    ${LITE_DIR}/src/backend/arm/opclib/*.cc
    ${LITE_DIR}/src/backend/arm/opclib/fp32/*.cc
    ${LITE_DIR}/src/backend/arm/opclib/int8/*.cc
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

file(GLOB_RECURSE TEST_CASE_KERNEL_SRC
    ${TEST_DIR}/kernel/cpu/arm/fp32/*.cc
    ${TEST_DIR}/kernel/cpu/arm/int8/*.cc
)

set(TEST_SRC
    ${TEST_LITE_SRC}
    ${KERNEL_OP_SRC}
    ${TEST_KERNEL_SRC}
    ${TEST_CASE_KERNEL_SRC}
    ${TEST_DIR}/common/common_test.cc
    ${TEST_DIR}/common/test_lite_main.cc
    ${TEST_DIR}/kernel/cpu/arm/common/pack_tests.cc
    ${TEST_DIR}/device/cpu/arm/infer_test.cc
    ${LITE_DIR}/common/file_utils.cc
    ${LITE_DIR}/common/utils.cc
#        ${TEST_DIR}/device/cpu/arm/graph_test.cc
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

#JB add network test
list(APPEND TEST_SRC  ${TEST_DIR}/device/cpu/arm/network_test.cc)


add_executable(lite-test ${TEST_SRC})

if (BUILD_CONVERTER)
    target_link_libraries(lite-test dl anf_mid_ ${SECUREC_LIBRARY} ${GTEST_LIBRARY}
            converter_common_mid
            tflite_parser_mid
            caffe_parser_mid
            mindspore_importer_mid
            node_mid
            graph_pass_mid
            fusion_mid
            protobuf
            quantizer_mid
            pthread
            mindspore-lite)
else()
    target_link_libraries(lite-test dl anf_mid_ ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
endif()

