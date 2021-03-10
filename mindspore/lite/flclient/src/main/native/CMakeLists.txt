cmake_minimum_required(VERSION 3.14)

project(FederalLearning)

option(SUPPORT_GPU "if support gpu" off)
set(BUILD_LITE "on")
set(SUPPORT_TRAIN "on")
set(PLATFORM_ARM "on")

set(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../)
set(LITE_DIR ${TOP_DIR}/mindspore/lite)
set(MS_VERSION_MAJOR ${MS_VERSION_MAJOR})
set(MS_VERSION_MINOR ${MS_VERSION_MINOR})
set(MS_VERSION_REVISION ${MS_VERSION_REVISION})
set(CMAKE_C_FLAGS
    "${CMAKE_C_FLAGS} -DMS_VERSION_MAJOR=${MS_VERSION_MAJOR} -DMS_VERSION_MINOR=${MS_VERSION_MINOR} "
    "-DMS_VERSION_REVISION=${MS_VERSION_REVISION}")
set(CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -DMS_VERSION_MAJOR=${MS_VERSION_MAJOR} -DMS_VERSION_MINOR=${MS_VERSION_MINOR} "
      "-DMS_VERSION_REVISION=${MS_VERSION_REVISION}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/linux)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)
if(ENABLE_MICRO)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/runtime)
endif()
include_directories(${LITE_DIR}) ## lite include
include_directories(${TOP_DIR}) ## api include
include_directories(${TOP_DIR}/mindspore/core/) ## core include
include_directories(${LITE_DIR}/build) ## flatbuffers

if(ENABLE_MICRO)
set(OP_SRC
    src/nnacl/arithmetic_common.c
    src/nnacl/common_func.c
    src/nnacl/fp32/activation.c
    src/nnacl/fp32/arithmetic.c
    src/nnacl/fp32/common_func.c
    src/nnacl/fp32/conv.c
    src/nnacl/fp32/matmul.c
    src/nnacl/fp32/softmax.c
    src/nnacl/fp32_grad/activation_grad.c
    src/nnacl/fp32_grad/gemm.c
    src/nnacl/fp32_grad/pack_ext.c
    src/nnacl/fp32_grad/pooling_grad.c
    src/nnacl/int8/conv_int8.c
    src/nnacl/int8/matmul_int8.c
    src/nnacl/minimal_filtering_generator.c
    src/nnacl/pack.c
    src/nnacl/quantization/fixed_point.c
    src/nnacl/reshape.c
    src/nnacl/winograd_transform.c
    src/nnacl/winograd_utils.c
    src/runtime/kernel/fp32/max_pooling.c
    src/runtime/kernel/fp32_grad/apply_momentum.c
    src/runtime/kernel/fp32_grad/biasadd_grad.c
    src/runtime/kernel/fp32_grad/compute_gradient.c
    src/runtime/kernel/fp32_grad/conv_filter_grad.c
    src/runtime/kernel/fp32_grad/conv_input_grad.c
    src/runtime/kernel/fp32_grad/init_matrix.c
    src/runtime/kernel/fp32_grad/sparse_softmax_cross_entropy_with_logist.c
    src/runtime/load_input.c
    src/fl_lenet.c
    src/weight_files/fl_lenet_weight_epoch_0.c
)
else()
    set(OP_SRC
            src/lenet_train.cpp
            )
    endif()
if(ENABLE_MICRO)
    set(SRC_FILES
            flearning.cpp)
    else()
set(SRC_FILES
        lenet_train_jni.cpp
        )
endif()
find_library(log-lib glog)

add_library(fl SHARED ${SRC_FILES} ${OP_SRC})
target_link_libraries(fl mindspore-lite  glog)
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib/)

install(TARGETS fl LIBRARY DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/lib)