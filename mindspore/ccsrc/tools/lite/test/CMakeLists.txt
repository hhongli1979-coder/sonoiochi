include(${CMAKE_CURRENT_SOURCE_DIR}/../../../../../cmake/dependency_gtest.cmake)

#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-rpath,$ORIGIN:$ORIGIN/lib")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")

# add shared link library
# COMMON_SRC
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/gvar/typeid_manager.cc
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/common/trans.cc
        ${SRC_DIR}/common/lite/trans_extends.cc
        ${SRC_DIR}/utils/any.cc
        ${SRC_DIR}/utils/base_ref.cc
        ${SRC_DIR}/utils/graph_utils.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/utils/misc.cc
        ${SRC_DIR}/utils/profile.cc
        ${SRC_DIR}/utils/lite/graph_utils_extends.cc
        ${SRC_DIR}/debug/info.cc
        ${SRC_DIR}/debug/trace_base.cc
        ${SRC_DIR}/debug/trace_info.cc
        ${SRC_DIR}/debug/label.cc
        ${SRC_DIR}/operator/ops.cc
        ${SRC_DIR}/operator/lite/ops_extends.cc
        ${SRC_DIR}/pybind_api/export_flags.cc
        )
# IR
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/ir/lite/anf_extends.cc
        ${SRC_DIR}/ir/lite/dtype_extends.cc
        ${SRC_DIR}/ir/lite/meta_tensor_extends.cc
        ${SRC_DIR}/ir/lite/named_extends.cc
        ${SRC_DIR}/ir/lite/tensor.cc
        ${SRC_DIR}/ir/lite/value_extends.cc
        ${SRC_DIR}/ir/lite/dtype/type_extends.cc
        ${SRC_DIR}/ir/dtype/container.cc
        ${SRC_DIR}/ir/dtype/number.cc
        ${SRC_DIR}/ir/dtype/type.cc
        ${SRC_DIR}/ir/dtype/empty.cc
        ${SRC_DIR}/ir/dtype/ref.cc
        ${SRC_DIR}/ir/anf.cc
        ${SRC_DIR}/ir/base.cc
        ${SRC_DIR}/ir/dtype.cc
        ${SRC_DIR}/ir/func_graph.cc
        ${SRC_DIR}/ir/manager.cc
        ${SRC_DIR}/ir/named.cc
        ${SRC_DIR}/ir/primitive_base.cc
        ${SRC_DIR}/ir/scope.cc
        ${SRC_DIR}/ir/meta_tensor.cc
        ${SRC_DIR}/ir/value.cc
        )
# PIPELINE
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/pipeline/static_analysis/dshape.cc
        )
# KERNEL
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/kernel/kernel_build_info.cc
        )
# SESSION
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/session/lite/anf_runtime_algorithm_extends.cc
        ${SRC_DIR}/session/lite/session_basic_extends.cc
        ${SRC_DIR}/session/anf_runtime_algorithm.cc
        ${SRC_DIR}/session/anf_runtime_algorithm.cc
        ${SRC_DIR}/session/session_basic.cc
        ${SRC_DIR}/session/mixed_session.cc
        ${SRC_DIR}/session/kernel_graph.cc
        ${SRC_DIR}/session/session_factory.cc
        )
# DEVICE
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/device/kernel_info.cc
        ${SRC_DIR}/device/kernel_runtime.cc
        ${SRC_DIR}/device/lite/kernel_runtime_extends.cc
        )
# UTILS
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/tools/lite/fb_to_anf/minnie_build_graph.cc
        #        ${SRC_DIR}/utils/context/ms_context.cc
        )
# ARM
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/kernel/cpu/cpu_kernel.cc
        ${SRC_DIR}/kernel/cpu/arm/common/convolution_common.cc
        ${SRC_DIR}/kernel/cpu/arm/common/pack.cc
        ${SRC_DIR}/kernel/cpu/arm/fp32/convolution.cc
        ${SRC_DIR}/kernel/cpu/arm/fp32/convolution_3x3.cc
        ${SRC_DIR}/kernel/cpu/arm/fp32/convolution_winograd.cc
        ${SRC_DIR}/kernel/cpu/arm/fp32/concat.cc
        ${SRC_DIR}/kernel/cpu/arm/fp32/reshape.cc
        ${SRC_DIR}/kernel/cpu/arm/optimized/winograd_utils.cc
        ${SRC_DIR}/kernel/cpu/arm/optimized/winograd_transform.cc
        ${SRC_DIR}/kernel/cpu/arm/optimized/optimized_op.cc
        ${SRC_DIR}/kernel/cpu/arm/quantization/quantize.cc
        ${SRC_DIR}/kernel/cpu/arm/uint8/convolution_uint8.cc
        ${SRC_DIR}/kernel/cpu/arm/uint8/convolution_3x3_uint8.cc
        ${SRC_DIR}/kernel/cpu/arm/uint8/concat_uint8.cc
        )

if (PLATFORM_ARM64 OR PLATFORM_ARM32)
        # fp16
    if (ENABLE_FP16)
        set(MINNIE_SRC
            ${MINNIE_SRC}
            ${SRC_DIR}/kernel/cpu/arm/fp16/convolution_fp16.cc
        )
    endif ()
    # assembly
    set(ASSEMBLY_SRC
            ${ASSEMBLY_SRC}
            ${SRC_DIR}/kernel/cpu/arm/fp32/assembly/arm64/IndirectGemm8x8.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(MINNIE_SRC
            ${MINNIE_SRC}
            ${ASSEMBLY_SRC}
            )
endif()

# test src
set(TEST_DIR ${TOP_DIR}/tests/ut/cpp)
include_directories(${TEST_DIR})
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${TEST_DIR}/common/common_test.cc
        ${TEST_DIR}/common/test_lite_main.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_3x3_test.cc
        ${TEST_DIR}/kernel/cpu/arm/fp32/convolution_fp32_winograd_test.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_test.cc
        ${TEST_DIR}/kernel/cpu/arm/uint8/convolution_uint8_3x3_test.cc
)
if (PLATFORM_ARM64 OR PLATFORM_ARM32)
    if (ENABLE_FP16)
        set(MINNIE_SRC
                ${MINNIE_SRC}
                ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_test.cc
                ${TEST_DIR}/kernel/cpu/arm/fp16/convolution_fp16_3x3_test.cc
                )
    endif ()
endif()

add_executable(lite-test
        ${MINNIE_SRC}
        ## interface
        ${SRC_DIR}/session/lite/session.cc

        )
#add_dependencies(minnieir minnie_fbs)
target_link_libraries(lite-test ${SECUREC_LIBRARY} ${GTEST_LIBRARY})
