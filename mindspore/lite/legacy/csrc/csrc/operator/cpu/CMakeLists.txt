cmake_minimum_required(VERSION 3.12)
project(msoptimize)
set(CMAKE_CXX_STANDARD 11)

set(BUILDIN_CPU_OP_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(PREDICT_DIR ${BUILDIN_CPU_OP_DIR}/../../../)

include_directories(${BUILDIN_CPU_OP_DIR})

######################### file directory ################################
set(FP16_ASSEMBLY_FILE_ARM64
    ${BUILDIN_CPU_OP_DIR}/fp16/assembly/arm64/ConvKernel8x8-f16-f16-aarch64-neon.S
    ${BUILDIN_CPU_OP_DIR}/fp16/assembly/arm64/ConvKernel8x8-f16-f16-k1x1-aarch64-neon.S
)

set(UINT8_ASSEMBLY_FILE_ARM64
    ${CMAKE_CURRENT_SOURCE_DIR}/uint8/assembly/arm64/MSGemmint8to32_8x4_Unit_optimized.S
)

set(FP16_CC_FILE
    ${CMAKE_CURRENT_SOURCE_DIR}/fp16/convolution_float16.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fp16/deconvolution_float16.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fp16/convolution_depthwise_float16.cc
)

######################### share library build ################################
set(OPTIMIZE_OPS "common_c/optimize_op_handler.c")

set_property(SOURCE ${UINT8_ASSEMBLY_FILE_ARM64} PROPERTY LANGUAGE C)
list(APPEND OPTIMIZE_OPS ${UINT8_ASSEMBLY_FILE_ARM64})

if(ENABLE_FLOAT16)
    set(OPTIMIZE_OPS ${OPTIMIZE_OPS} ${FP16_CC_FILE})
    set_property(SOURCE ${FP16_ASSEMBLY_FILE_ARM64} PROPERTY LANGUAGE C)
    list(APPEND OPTIMIZE_OPS ${FP16_ASSEMBLY_FILE_ARM64})
endif()

if(ENABLE_PREDICT_ARM64)

    string(REPLACE "-fvisibility=hidden" "-fvisibility=default" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8.2-a+dotprod+fp16")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a+dotprod+fp16")
    add_library(msoptimize SHARED ${OPTIMIZE_OPS})
    set_target_properties(msoptimize PROPERTIES CLEAN_DIRECT_OUTPUT 1)

    add_custom_command(TARGET msoptimize POST_BUILD
        COMMAND ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/aarch64-linux-android/bin/strip
        ${PREDICT_DIR}/build/src/operator/cpu/libmsoptimize.so)

    add_custom_command(TARGET msoptimize POST_BUILD
        COMMAND rm -rf ${PREDICT_DIR}/output/lib/libmsoptimize.so
        COMMAND mkdir -pv ${PREDICT_DIR}/output/lib
        COMMAND cp ${PREDICT_DIR}/build/src/operator/cpu/libmsoptimize.so ${PREDICT_DIR}/output/lib/)

endif()
