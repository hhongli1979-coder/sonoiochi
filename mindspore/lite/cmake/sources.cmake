set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-return-type")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")

# add shared link library
# COMMON_SRC
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/gvar/typeid_manager.cc
        ${SRC_DIR}/gvar/logging_level.cc
        ${SRC_DIR}/common/trans.cc
        ${SRC_DIR}/common/lite/trans_extends.cc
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
        ${SRC_DIR}/../lite/src/ir/tensor.cc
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
        ${SRC_DIR}/pipeline/lite/static_analysis/abstract_base.cc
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
        ${SRC_DIR}/session/kernel_graph.cc
        ${SRC_DIR}/session/session_factory.cc
        )
# DEVICE
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/../lite/src/runtime/allocator.cc
        ${SRC_DIR}/../lite/src/runtime/runtime_api.cc
        ${SRC_DIR}/../lite/src/runtime/thread_pool.cc
        ${SRC_DIR}/../lite/src/runtime/workspace_pool.cc
        ${SRC_DIR}/../lite/src/context.cc
        ${SRC_DIR}/../lite/src/executor.cc
        ${SRC_DIR}/../lite/src/scheduler.cc
        ${SRC_DIR}/../lite/src/lite_session.cc
        ${SRC_DIR}/../lite/src/lite_kernel.cc
        ${SRC_DIR}/../lite/src/kernel_factory.cc
        ${SRC_DIR}/../lite/src/kernel_registry.cc
        ${SRC_DIR}/../lite/src/train/lite_kernel_runtime.cc
        ${SRC_DIR}/../lite/src/train/train_session.cc
        #     ${SRC_DIR}/device/cpu/arm/runtime/thread_pool.cc
  #      ${SRC_DIR}/device/cpu/arm/runtime/runtime_api.cc
#        ${SRC_DIR}/device/cpu/arm/common/ms_collection.cc
 #       ${SRC_DIR}/device/cpu/arm/common/ms_atomic.cc
        ${SRC_DIR}/device/kernel_info.cc
        ${SRC_DIR}/device/kernel_runtime.cc
        ${SRC_DIR}/device/lite/kernel_runtime_extends.cc
        )
# UTILS
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/../lite/src/load_anf/load_anf.cc
        ${SRC_DIR}/utils/any.cc
        ${SRC_DIR}/utils/base_ref.cc
        ${SRC_DIR}/utils/base_ref_utils.cc
        ${SRC_DIR}/utils/graph_utils.cc
        ${SRC_DIR}/utils/log_adapter.cc
        ${SRC_DIR}/utils/misc.cc
        ${SRC_DIR}/utils/profile.cc
        ${SRC_DIR}/utils/lite/graph_utils_extends.cc
        )
# ARM
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/../lite/src/populate_parameter.cc
        ${SRC_DIR}/../lite/src/backend/arm/base/convolution_common.cc
        ${SRC_DIR}/../lite/src/backend/arm/base/common.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/pack.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/convolution.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/convolution_3x3.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/convolution_1x1.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/convolution_winograd.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/fullconnection.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/bias.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/concat.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/matmul.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/reshape.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/pooling.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/activation.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/nchw2nhwc.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/nhwc2nchw.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/reduce.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/softmax.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/convolution_depthwise.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/fused_batchnorm.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/arithmetic.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/arithmetic_self.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/power.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/expandDims.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/argminmax.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/ceil.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/cast.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/range.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/rank.cc
        ${SRC_DIR}/../lite/src/backend/arm/fp32/addn.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/reshape.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/concat.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/pooling.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/softmax.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/nchw2nhwc.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/nhwc2nchw.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/fused_batchnorm.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/winograd_utils.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/strassen_matmul.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/winograd_transform.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/conv.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/arithmetic.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/fullconnection.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/quantization/quantize.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/reduce.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/expandDims.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/arithmetic_self.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/arg_min_max.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/cast.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/common_func.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/range.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/rank.cc
        ${SRC_DIR}/../lite/src/backend/arm/opclib/ceil.cc
        ${SRC_DIR}/../lite/src/backend/arm/uint8/convolution_uint8.cc
        ${SRC_DIR}/../lite/src/backend/arm/uint8/convolution_3x3_uint8.cc
        ${SRC_DIR}/../lite/src/backend/arm/uint8/concat_uint8.cc
        )

## interface
set(MINNIE_SRC
        ${MINNIE_SRC}
        ${SRC_DIR}/../lite/src/model.cc
        )


# fp16
if (ENABLE_FP16)
    set(MINNIE_SRC
            ${MINNIE_SRC}
            ${SRC_DIR}/../lite/src/backend/arm/fp16/convolution_fp16.cc
            ${SRC_DIR}/../lite/src/backend/arm/fp16/convolution_3x3_fp16.cc
            )
endif ()


if (PLATFORM_ARM64)
    # assembly
    set(ASSEMBLY_SRC
            ${ASSEMBLY_SRC}
            ${SRC_DIR}/../lite/src/backend/arm/opclib/assembly/arm64/matrix_add.S
            ${SRC_DIR}/../lite/src/backend/arm/opclib/assembly/arm64/IndirectGemmFp32_8x8.s
            ${SRC_DIR}/../lite/src/backend/arm/opclib/assembly/arm64/IndirectGemmFp16_16x8.s
            ${SRC_DIR}/../lite/src/backend/arm/opclib/assembly/arm64/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(MINNIE_SRC
            ${MINNIE_SRC}
            ${ASSEMBLY_SRC}
            )
endif()

if (PLATFORM_ARM32)
    # assembly
    set(ASSEMBLY_SRC
            ${ASSEMBLY_SRC}
            ${SRC_DIR}/../lite/src/backend/arm/opclib/assembly/arm32/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(MINNIE_SRC
            ${MINNIE_SRC}
            ${ASSEMBLY_SRC}
            )
endif()
