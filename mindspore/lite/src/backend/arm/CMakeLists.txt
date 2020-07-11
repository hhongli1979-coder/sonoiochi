set(KERNEL_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/base/common.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/base/layout_transform.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/base/convolution_base.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution_3x3.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution_1x1.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution_winograd.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/fullconnection.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/bias.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/concat.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/ceil.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/tile.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/topk.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/matmul.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/reshape.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/pooling.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/activation.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/nchw2nhwc.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/nhwc2nchw.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/reduce.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/softmax.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution_depthwise.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/fused_batchnorm.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/arithmetic.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/arithmetic_self.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/power.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/expandDims.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/argminmax.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/cast.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/range.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/rank.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/pack.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/reshape.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/concat.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/ceil.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/tile.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/topk.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/pooling.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/softmax.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/nchw2nhwc.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/nhwc2nchw.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/fused_batchnorm.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/winograd_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/strassen_matmul.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/winograd_transform.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/conv.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/arithmetic.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/fullconnection.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/quantization/quantize.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/reduce.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/expandDims.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/arithmetic_self.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/arg_min_max.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/cast.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/common_func.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/range.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/opclib/rank.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/int8/convolution_int8.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/int8/convolution_3x3_int8.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/int8/concat_int8.cc
        )

if (PLATFORM_ARM64)
    # assembly
    set(ASSEMBLY_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/opclib/assembly/arm64/matrix_add.S
            ${CMAKE_CURRENT_SOURCE_DIR}/opclib/assembly/arm64/IndirectGemmFp32_8x8.s
            ${CMAKE_CURRENT_SOURCE_DIR}/opclib/assembly/arm64/IndirectGemmFp16_16x8.s
            ${CMAKE_CURRENT_SOURCE_DIR}/opclib/assembly/arm64/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(KERNEL_SRC
            ${KERNEL_SRC}
            ${ASSEMBLY_SRC}
            )
endif()

if (PLATFORM_ARM32)
    # assembly
    set(ASSEMBLY_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/opclib/assembly/arm32/IndirectGemmInt16to32_8x4.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    set(KERNEL_SRC
            ${KERNEL_SRC}
            ${ASSEMBLY_SRC}
            )
endif()

if (ENABLE_FP16)
    set(KERNEL_SRC
            ${KERNEL_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/fp16/convolution_fp16.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/fp16/convolution_3x3_fp16.cc
            )
endif ()
