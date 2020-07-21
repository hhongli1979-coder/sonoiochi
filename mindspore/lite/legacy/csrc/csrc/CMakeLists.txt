cmake_minimum_required(VERSION 3.12)
project(mspredict-c)

set(CMAKE_CXX_STANDARD 11)

set(3RD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party)
set(INNER_CPU_DIR operator/cpu)
set(INNER_NPU_DIR operator/npu)
set(PREDICT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(PREDICT_CSRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../csrc)

include_directories(${PREDICT_DIR})
include_directories(${INNER_CPU_DIR})
include_directories(.)
include_directories(${PREDICT_DIR}/cinclude)

if(NOT APPLE)
  link_directories(${PREDICT_DIR}/output/lib/)
endif()

#disable c++ shared lib
if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)
  set(CMAKE_SHARED_LINKER_FLAGS "-nostdlib++ ${CMAKE_SHARED_LINKER_FLAGS}")
  set(CMAKE_EXE_LINKER_FLAGS "-nostdlib++ ${CMAKE_EXE_LINKER_FLAGS}")
endif()

######################### assembly file ################################
set(ASSEMBLY_FLOAT32_SRC_ARM64
        operator/cpu/fp32/assembly/arm64/MSAddBiasRelu6.S
        operator/cpu/fp32/assembly/arm64/MSAddBiasRelu.S
        operator/cpu/fp32/assembly/arm64/MSAddBias.S
        operator/cpu/fp32/assembly/arm64/MSExpC8.S
        operator/cpu/fp32/assembly/arm64/MSConvDwF23MulTransUnit.S
        operator/cpu/fp32/assembly/arm64/MSConvDwF23SourceTransUnit.S
        operator/cpu/fp32/assembly/arm64/MSConvRunForLineDepthwise.S
        operator/cpu/fp32/assembly/arm64/MSConvRunForUnitDepthWise.S
        operator/cpu/fp32/assembly/arm64/MSConvSlideWindowBorder.S
        operator/cpu/fp32/assembly/arm64/MSConvSlideWindowMiddle.S
        operator/cpu/fp32/assembly/arm64/MSCopyC4WithStride.S
        operator/cpu/fp32/assembly/arm64/MSDeconvRunForUnitDepthWise.S
        operator/cpu/fp32/assembly/arm64/MSGemmFloatCommon_4.S
        operator/cpu/fp32/assembly/arm64/MSGemmFloatOne_4.S
        operator/cpu/fp32/assembly/arm64/MSGemmFloatUnit_4.S
        operator/cpu/fp32/assembly/arm64/MSMatrixAdd.S
        operator/cpu/fp32/assembly/arm64/MSMatrixProd.S
        operator/cpu/fp32/assembly/arm64/MSMatrixSub.S
        operator/cpu/fp32/assembly/arm64/MSPackC4.S
        operator/cpu/fp32/assembly/arm64/MSUnpackC4.S
        operator/cpu/fp32/assembly/arm64/StrassenMergeCFunction.S
    )

set(ASSEMBLY_FLOAT32_SRC_ARM32
        operator/cpu/fp32/assembly/arm32/MSAddBiasRelu6.S
        operator/cpu/fp32/assembly/arm32/MSAddBiasRelu.S
        operator/cpu/fp32/assembly/arm32/MSAddBias.S
        operator/cpu/fp32/assembly/arm32/MSExpC8.S
        operator/cpu/fp32/assembly/arm32/MSConvDwF23MulTransUnit.S
        operator/cpu/fp32/assembly/arm32/MSConvDwF23SourceTransUnit.S
        operator/cpu/fp32/assembly/arm32/MSConvRunForLineDepthwise.S
        operator/cpu/fp32/assembly/arm32/MSConvRunForUnitDepthWise.S
        operator/cpu/fp32/assembly/arm32/MSConvSlideWindowBorder.S
        operator/cpu/fp32/assembly/arm32/MSConvSlideWindowMiddle.S
        operator/cpu/fp32/assembly/arm32/MSCopyC4WithStride.S
        operator/cpu/fp32/assembly/arm32/MSDeconvRunForUnitDepthWise.S
        operator/cpu/fp32/assembly/arm32/MSGemmFloatCommon_4.S
        operator/cpu/fp32/assembly/arm32/MSGemmFloatOne_4.S
        operator/cpu/fp32/assembly/arm32/MSGemmFloatUnit_4.S
        operator/cpu/fp32/assembly/arm32/MSMatrixAdd.S
        operator/cpu/fp32/assembly/arm32/MSMatrixProd.S
        operator/cpu/fp32/assembly/arm32/MSMatrixSub.S
        operator/cpu/fp32/assembly/arm32/MSPackC4.S
        operator/cpu/fp32/assembly/arm32/MSUnpackC4.S
        operator/cpu/fp32/assembly/arm32/StrassenMergeCFunction.S
    )

set(ASSEMBLY_UINT8_SRC_ARM64
        operator/cpu/uint8/assembly/arm64/MSLoadU8AndSum.S
        operator/cpu/uint8/assembly/arm64/MSQuanToDestUint8.S
        operator/cpu/uint8/assembly/arm64/MSConvRunForLineDepthWiseUint8.S
        operator/cpu/uint8/assembly/arm64/MSConvRunForUnitDepthWiseUint8.S
        operator/cpu/uint8/assembly/arm64/MSGemmint8to32_8x4_Unit.S
        operator/cpu/uint8/assembly/arm64/MSUInt8ToInt16WithOffsetC4Fast.S
    )

set(ASSEMBLY_UINT8_SRC_ARM32
        operator/cpu/uint8/assembly/arm32/MSLoadU8AndSum.S
        operator/cpu/uint8/assembly/arm32/MSQuanToDestUint8.S
        operator/cpu/uint8/assembly/arm32/MSConvRunForLineDepthWiseUint8.S
        operator/cpu/uint8/assembly/arm32/MSConvRunForUnitDepthWiseUint8.S
        operator/cpu/uint8/assembly/arm32/MSGemmint8to32_8x4_Unit.S
        operator/cpu/uint8/assembly/arm32/MSUInt8ToInt16WithOffsetC4Fast.S
    )

######################### cc file ################################
set(MSPREDICT_PUB_HDRS
    ${PREDICT_DIR}/cinclude/context.h
    ${PREDICT_DIR}/cinclude/errorcode.h
    ${PREDICT_DIR}/cinclude/session.h
    ${PREDICT_DIR}/cinclude/tensor.h
    )

set(MSPREDICT_PUB_SCHEMA_HDRS
    ${PREDICT_DIR}/schema_c/ms_generated.h
    ${PREDICT_DIR}/schema_c/op_generated.h
)

set(MSPREDICT_PUB_FLAT_HDRS
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/base.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/code_generators.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/flatbuffers.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/flatc.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/flexbuffers.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/grpc.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/hash.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/idl.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/minireflect.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/reflection.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/reflection_generated.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/registry.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/stl_emulation.h
    ${PREDICT_DIR}/../third_party/flatbuffers/include/flatbuffers/util.h
    )

set(MSPREDICT_PUB_DLPACK_HDRS
    ${PREDICT_DIR}/../third_party/dlpack/include/dlpack/dlpack.h
    )

set(PREDICT_RUNTIME_SRC
    ${PREDICT_CSRC_DIR}/runtime/allocator.cc
    ${PREDICT_CSRC_DIR}/runtime/runtime_api.cc
    ${PREDICT_CSRC_DIR}/runtime/thread_pool.cc
    ${PREDICT_CSRC_DIR}/context.cc
    ${PREDICT_CSRC_DIR}/inner_context.cc
    ${PREDICT_CSRC_DIR}/graph.cc
    ${PREDICT_CSRC_DIR}/graph_execution.cc
    ${PREDICT_CSRC_DIR}/node.cc
    ${PREDICT_CSRC_DIR}/op.cc
    ${PREDICT_CSRC_DIR}/op_common.cc
    ${PREDICT_CSRC_DIR}/op_factory.cc
    ${PREDICT_CSRC_DIR}/op_registry.cc
    ${PREDICT_CSRC_DIR}/session.cc
    ${PREDICT_CSRC_DIR}/tensor.cc
    ${PREDICT_CSRC_DIR}/pass.cc
    ${PREDICT_CSRC_DIR}/fusion_transpose_pass.cc
    )

set(PREDICT_COMMON
        ${PREDICT_DIR}/common_c/mslog.cc
        ${PREDICT_DIR}/common_c/utils.cc
        ${PREDICT_DIR}/common_c/ms_collection.cc
        ${PREDICT_DIR}/common_c/ms_atomic.cc
        )

set(QUANTIZATION_SRC
        operator/cpu/common/fixed_point.h
        operator/cpu/uint8/op_func_comm_uint8.cc
        operator/cpu/uint8/convolution_uint8.cc
        operator/cpu/uint8/convolution_depthwise_uint8.cc
        operator/cpu/uint8/add_uint8.cc
        operator/cpu/uint8/avgPooling_uint8.cc
        operator/cpu/uint8/maxPooling_uint8.cc
        operator/cpu/uint8/concat_uint8.cc
        operator/cpu/uint8/sigmoid_uint8.cc
        operator/cpu/uint8/reshape_uint8.cc
        operator/cpu/uint8/softmax_uint8.cc
        operator/cpu/uint8/hswish_uint8.cc
        operator/cpu/uint8/hsigmoid_uint8.cc
    )

set(OPERATION_FP32_SRC
        operator/cpu/fp32/convolution_common.cc
        operator/cpu/fp32/concat_fp32.cc
        operator/cpu/fp32/softmax_fp32.cc
        operator/cpu/fp32/pooling_fp32.cc
        operator/cpu/fp32/add_fp32.cc
        operator/cpu/fp32/addn_fp32.cc
        operator/cpu/fp32/activation_fp32.cc
        operator/cpu/fp32/caffe_crop_fp32.cc
        operator/cpu/fp32/eltwise_fp32.cc
        operator/cpu/fp32/floor_div_mod_fp32.cc
    #${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/argminmax_fp32.cc
        operator/cpu/fp32/split_fp32.cc
    #${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/convolution_3x3.cc
    #${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/convolution_winogard.cc
    #${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/convolution_1x1.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/deconvolution_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/deconvolution_depthwise.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/fullyconnect_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/matmul_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/convolution_depthwise_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/tflite_detection_postprocess.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/space_to_batch_nd_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/space_to_depth_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/sparse_to_dense_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/rsqrt_fp32.cc
#    ${CMAKE_CURRENT_SOURCE_DIR}/operator/cpu/fp32/batch_matmul_fp32.cc
    )

set(INNER_CPU_CREATOR
    ${INNER_CPU_DIR}/creator/nchw2nhwc.cc
    ${INNER_CPU_DIR}/creator/nhwc2nchw.cc
    ${INNER_CPU_DIR}/creator/convolution.cc
#    ${INNER_CPU_DIR}/creator/convolution_depthwise.cc
    ${INNER_CPU_DIR}/creator/add.cc
    ${INNER_CPU_DIR}/creator/elementwise.cc
    ${INNER_CPU_DIR}/creator/deconvolution.cc
    ${INNER_CPU_DIR}/creator/pad.cc
    ${INNER_CPU_DIR}/creator/range.cc
    ${INNER_CPU_DIR}/creator/reduce.cc
    ${INNER_CPU_DIR}/creator/reverse.cc
    ${INNER_CPU_DIR}/creator/reverse_sequence.cc
    ${INNER_CPU_DIR}/creator/shape.cc
    ${INNER_CPU_DIR}/creator/split.cc
    ${INNER_CPU_DIR}/creator/resize.cc
    ${INNER_CPU_DIR}/creator/transpose.cc
    ${INNER_CPU_DIR}/creator/realdiv.cc
    ${INNER_CPU_DIR}/creator/squeeze.cc
    ${INNER_CPU_DIR}/creator/stack.cc
    ${INNER_CPU_DIR}/creator/tile.cc
    #${INNER_CPU_DIR}/creator/matmul.cc
    ${INNER_CPU_DIR}/creator/pooling.cc
    ${INNER_CPU_DIR}/creator/reshape.cc
    ${INNER_CPU_DIR}/creator/leakyrelu.cc
    ${INNER_CPU_DIR}/creator/biasadd.cc
    ${INNER_CPU_DIR}/creator/activation.cc
    ${INNER_CPU_DIR}/creator/fused_batchnorm.cc
    ${INNER_CPU_DIR}/creator/caffe_batchnorm.cc
    ${INNER_CPU_DIR}/creator/scale.cc
    ${INNER_CPU_DIR}/creator/cast.cc
    ${INNER_CPU_DIR}/creator/quant_dtype_cast.cc
    ${INNER_CPU_DIR}/creator/eltwise.cc
    ${INNER_CPU_DIR}/creator/power.cc
    ${INNER_CPU_DIR}/creator/caffe_prelu.cc
    ${INNER_CPU_DIR}/creator/mul.cc
    ${INNER_CPU_DIR}/creator/sub.cc
#    ${INNER_CPU_DIR}/creator/rsqrt.cc
    ${INNER_CPU_DIR}/creator/mean.cc
    ${INNER_CPU_DIR}/creator/concat.cc
#    ${INNER_CPU_DIR}/creator/fullyconnect.cc
#    ${INNER_CPU_DIR}/creator/expand_dim.cc
    ${INNER_CPU_DIR}/creator/softmax.cc
#    ${INNER_CPU_DIR}/creator/argminmax.cc
    ${INNER_CPU_DIR}/creator/caffe_crop.cc
#    ${INNER_CPU_DIR}/creator/strided_slice.cc
#    ${INNER_CPU_DIR}/creator/slice.cc
#    ${INNER_CPU_DIR}/creator/permute.cc
#    ${INNER_CPU_DIR}/creator/minmax.cc
#    ${INNER_CPU_DIR}/creator/logical_and_or.cc
#    ${INNER_CPU_DIR}/creator/logical_not.cc
#    ${INNER_CPU_DIR}/creator/scatter_nd.cc
#    ${INNER_CPU_DIR}/creator/unique.cc
#    ${INNER_CPU_DIR}/creator/space_to_depth.cc
#    ${INNER_CPU_DIR}/creator/sparse_to_dense.cc
#    ${INNER_CPU_DIR}/creator/depth_to_space.cc
#    ${INNER_CPU_DIR}/creator/fill.cc
#    ${INNER_CPU_DIR}/creator/approximate.cc
#    ${INNER_CPU_DIR}/creator/floor_div_mod.cc
#    ${INNER_CPU_DIR}/creator/addn.cc
#    ${INNER_CPU_DIR}/creator/space_to_batch_nd.cc
#    ${INNER_CPU_DIR}/creator/local_response_norm.cc
#    ${INNER_CPU_DIR}/creator/unstack.cc
#    ${INNER_CPU_DIR}/creator/gather_nd.cc
#    ${INNER_CPU_DIR}/creator/gather.cc
#    ${INNER_CPU_DIR}/creator/topk.cc
#    ${INNER_CPU_DIR}/creator/rank.cc
#    ${INNER_CPU_DIR}/creator/squared_difference.cc
#    ${INNER_CPU_DIR}/creator/batch_matmul.cc
#    ${INNER_CPU_DIR}/creator/where.cc
#    ${INNER_CPU_DIR}/creator/one_hot.cc
#    ${INNER_CPU_DIR}/creator/less_equal.cc
    )

set(INNER_CPU_SRC
    ${INNER_CPU_DIR}/common/matrix_multiplication.cc
    ${INNER_CPU_DIR}/common/convolution_base.cc
    ${INNER_CPU_DIR}/common/conv_func_comm.cc
    ${INNER_CPU_DIR}/common/self_arithmetic_op.cc
    ${INNER_CPU_DIR}/common/op_func_comm.cc
    ${INNER_CPU_DIR}/common/winograd_utils.cc
    ${INNER_CPU_DIR}/common/matrix.cc
    )

set(INNER_NPU_SRC
    ${INNER_NPU_DIR}/npu_op_common.cc
    )

######################### mspredict-c build ################################
set(MSPREDICT_SRC
    ${PREDICT_RUNTIME_SRC}
    ${PREDICT_COMMON}
    ${INNER_CPU_SRC}
    ${INNER_CPU_CREATOR}
    ${QUANTIZATION_SRC}
    ${OPERATION_FP32_SRC}
    )

if(NOT ENABLE_PREDICT_ARM64 AND NOT ENABLE_PREDICT_ARM32)
  if(ENABLE_ASAN)
    set(CMAKE_BUILD_TYPE "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -o0 -fsanitize=address -fno-omit-frame-pointer -fsanitize=undefined")
  endif()
endif()

if(FLOAT16_DEBUG)
  set(MSPREDICT_SRC ${MSPREDICT_SRC} ${OPERATION_FP16_SRC})
endif()

if(DEFINED ARCHS)
  list(APPEND MSPREDICT_SRC reg_operators.cc)
endif()

if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)

  # for performance
  if(DEFINED ARCHS)
    string(REPLACE " -Werror " " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_C_PERFORMANCE_FLAGS "-fstrict-aliasing -ffunction-sections -fdata-sections -ffast-math")
    set(CMAKE_CXX_PERFORMANCE_FLAGS "-fstrict-aliasing -ffunction-sections -fdata-sections -ffast-math -fno-exceptions -fno-rtti")
  else()
    set(CMAKE_C_PERFORMANCE_FLAGS "-fomit-frame-pointer -fstrict-aliasing -ffunction-sections -fdata-sections -ffast-math")
    set(CMAKE_CXX_PERFORMANCE_FLAGS "-fomit-frame-pointer -fstrict-aliasing -ffunction-sections -fdata-sections -ffast-math -fno-exceptions -fno-rtti")
  endif()
  if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${CMAKE_C_PERFORMANCE_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_PERFORMANCE_FLAGS}")
  endif()

  add_definitions(-DMS_USE_NEON)
  # *.s *.S assembly
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^armv7" OR ARCHS MATCHES "^armv7(;armv7s)?")
    message(STATUS "*** Build for arm32")
    set(ARM_ASSEMBLY_SRC ${ASSEMBLY_UINT8_SRC_ARM32} ${ASSEMBLY_FLOAT32_SRC_ARM32})
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^aarch64" OR ARCHS MATCHES "arm64")
    message(STATUS "*** Build for arm64")
    set(ARM_ASSEMBLY_SRC ${ASSEMBLY_UINT8_SRC_ARM64} ${ASSEMBLY_FLOAT32_SRC_ARM64})
  endif()
  if(APPLE)
    set_source_files_properties(${ARM_ASSEMBLY_SRC} PROPERTIES COMPILE_FLAGS "-x assembler-with-cpp")
  endif()
  # set assembly file use c compiler flags
  set_property(SOURCE ${ARM_ASSEMBLY_SRC} PROPERTY LANGUAGE C)
  list(APPEND MSPREDICT_SRC ${ARM_ASSEMBLY_SRC})
endif(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)

if(SUPPORT_MOBILE_NPU)
  if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)
    set(MSPREDICT_SRC ${MSPREDICT_SRC}
            operator/npu/npu_op_common.cc
            operator/npu/npu_subgraph_node.cc
            operator/npu/npu_model_manager.cc
            operator/npu/npu_eltwise.cc
            operator/npu/npu_permute.cc
            operator/npu/npu_fused_batchnorm.cc
            operator/npu/npu_add.cc
            operator/npu/npu_concat.cc
            operator/npu/npu_pooling.cc
            operator/npu/npu_conv2d.cc
            operator/npu/npu_mean.cc
            operator/npu/npu_deconvolution.cc
            operator/npu/npu_convolution_depthwise.cc
            operator/npu/npu_activation.cc
            operator/npu/npu_resize.cc
            operator/npu/npu_activation_pass.cc
            operator/npu/npu_subgraph_pass.cc
            operator/npu/npu_quant_pass.cc
        )


    set(NPU_LIBS hiai hiai_ir hiai_ir_build)
  endif()
endif()

add_library(mspredict-c SHARED ${MSPREDICT_SRC})
set_target_properties(mspredict-c PROPERTIES CLEAN_DIRECT_OUTPUT 1)

add_library(mspredict-c_static STATIC ${MSPREDICT_SRC})
set_target_properties(mspredict-c_static PROPERTIES OUTPUT_NAME "mspredict-c")
set_target_properties(mspredict-c_static PROPERTIES CLEAN_DIRECT_OUTPUT 1)
if(DEFINED ARCHS)
  add_library(mspredict-c_fmk STATIC
      ${MSPREDICT_SRC}
      ${MSPREDICT_PUB_HDRS}
      ${MSPREDICT_PUB_SCHEMA_HDRS}
      ${MSPREDICT_PUB_FLAT_HDRS}
      ${MSPREDICT_PUB_DLPACK_HDRS}
      )
endif()

if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)
  if(DEFINED ARCHS)
    #build framework
    set_target_properties(mspredict-c_fmk PROPERTIES FRAMEWORK TRUE)
    set_target_properties(mspredict-c_fmk PROPERTIES
        OUTPUT_NAME "MSPREDICT"
        FRAMEWORK_VERSION C
        MSCOSX_FRAMEWORK_SHORT_VERSION_STRING 1.0
        MSCOSX_FRAMEWORK_BUNDLE_VERSION 1.0
        MACOSX_FRAMEWORK_INFO_PLIST ../tools/Info.plist
        XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY "iPhone Developer"
        XCODE_ATTRIBUTE_INSTALL_PATH "@rpath"
        )
    FOREACH(HDR ${MSPREDICT_PUB_HDRS})
      SET_SOURCE_FILES_PROPERTIES(${HDR} PROPERTIES MACOSX_PACKAGE_LOCATION Headers/)
    ENDFOREACH()
    FOREACH(HDR ${MSPREDICT_PUB_SCHEMA_HDRS})
      SET_SOURCE_FILES_PROPERTIES(${HDR} PROPERTIES MACOSX_PACKAGE_LOCATION Headers/schema_c/)
    ENDFOREACH()
    FOREACH(HDR ${MSPREDICT_PUB_DLPACK_HDRS})
      SET_SOURCE_FILES_PROPERTIES(${HDR} PROPERTIES MACOSX_PACKAGE_LOCATION Headers/dlpack/)
    ENDFOREACH()
    FOREACH(HDR ${MSPREDICT_PUB_FLAT_HDRS})
      SET_SOURCE_FILES_PROPERTIES(${HDR} PROPERTIES MACOSX_PACKAGE_LOCATION Headers/schema_c/flatbuffers/)
    ENDFOREACH()
    target_link_libraries(mspredict-c_fmk -Wl,-force_load ${TVM_KERNEL})
  else()
    target_link_libraries(mspredict-c -Wl,--whole-archive ${TVM_KERNEL} -Wl,--no-whole-archive
        ${NPU_LIBS} android log dl)
  endif()
elseif(ENABLE_COVERAGE)
  target_link_libraries(mspredict-c -Wl,--whole-archive ${TVM_KERNEL} -Wl,--no-whole-archive
      ${NPU_LIBS} pthread gcov)
else()
  if(APPLE)
    target_link_libraries(mspredict-c -Wl,-force_load ${TVM_KERNEL} pthread)
  else()
    target_link_libraries(mspredict-c -Wl,--whole-archive ${TVM_KERNEL} -Wl,--no-whole-archive
        ${NPU_LIBS} pthread)
  endif()
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release" AND NOT APPLE)
  if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)
    add_custom_command(TARGET mspredict-c POST_BUILD
        COMMAND ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/aarch64-linux-android/bin/strip "${PREDICT_BUILD_DIR}/csrc/libmspredict-c.so"
        )
  else()
    add_custom_command(TARGET mspredict-c POST_BUILD
        COMMAND strip "${PREDICT_BUILD_DIR}/csrc/libmspredict-c.so"
        )
  endif()
endif()

add_dependencies(mspredict-c_static mspredict-c)

if(NOT APPLE)
  add_custom_command(TARGET mspredict-c POST_BUILD
      COMMAND rm -rf ${PREDICT_DIR}/output/lib/libmspredict-c.so ${PREDICT_DIR}/output/include
      COMMAND mkdir -pv ${PREDICT_DIR}/output/lib
      COMMAND cp ${PREDICT_BUILD_DIR}/csrc/libmspredict-c.so ${PREDICT_DIR}/output/lib/
      COMMAND mkdir -pv ${PREDICT_DIR}/output/include
      COMMAND cp -r ${PREDICT_DIR}/cinclude/* ${PREDICT_DIR}/output/include
      COMMAND mkdir -pv ${PREDICT_DIR}/output/include/schema_c
      COMMAND cp ${PREDICT_DIR}/schema_c/ms_generated.h ${PREDICT_DIR}/output/include/schema_c/
      COMMAND cp ${PREDICT_DIR}/schema_c/op_generated.h ${PREDICT_DIR}/output/include/schema_c/
      )
endif()

if(NOT APPLE)
  if(ENABLE_PREDICT_ARM64 OR ENABLE_PREDICT_ARM32)
    add_custom_command(TARGET mspredict-c_static POST_BUILD
        COMMAND mkdir tmp -p
        COMMAND cd tmp
        COMMAND ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/bin/aarch64-linux-android-ar x ${PREDICT_BUILD_DIR}/csrc/libmspredict-c.a COMMAND ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/bin/aarch64-linux-android-ar cru libmspredict-c.a *.o
        COMMAND ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/bin/aarch64-linux-android-ranlib libmspredict-c.a
        COMMAND cp libmspredict-c.a ${PREDICT_DIR}/output/lib/
        COMMAND cp libmspredict-c.a ..
        )
  else()
    add_custom_command(TARGET mspredict-c_static POST_BUILD
        COMMAND mkdir -p tmp
        COMMAND cd tmp
        COMMAND ar x ${PREDICT_BUILD_DIR}/csrc/libmspredict-c.a
        COMMAND ar cru libmspredict-c.a *.o
        COMMAND ranlib libmspredict-c.a
        COMMAND cp libmspredict-c.a ${PREDICT_DIR}/output/lib/
        COMMAND cp libmspredict-c.a ..
        )
  endif()
endif()
