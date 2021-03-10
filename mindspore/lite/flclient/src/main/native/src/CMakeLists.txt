include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../include/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/runtime/)
set(OP_SRC
    nnacl/arithmetic_common.c
    nnacl/common_func.c
    nnacl/fp32/activation.c
    nnacl/fp32/arithmetic.c
    nnacl/fp32/common_func.c
    nnacl/fp32/conv.c
    nnacl/fp32/matmul.c
    nnacl/fp32/softmax.c
    nnacl/fp32_grad/activation_grad.c
    nnacl/fp32_grad/gemm.c
    nnacl/fp32_grad/pack_ext.c
    nnacl/fp32_grad/pooling_grad.c
    nnacl/int8/conv_int8.c
    nnacl/int8/matmul_int8.c
    nnacl/minimal_filtering_generator.c
    nnacl/pack.c
    nnacl/quantization/fixed_point.c
    nnacl/reshape.c
    nnacl/winograd_transform.c
    nnacl/winograd_utils.c
    runtime/kernel/fp32/max_pooling.c
    runtime/kernel/fp32_grad/apply_momentum.c
    runtime/kernel/fp32_grad/biasadd_grad.c
    runtime/kernel/fp32_grad/compute_gradient.c
    runtime/kernel/fp32_grad/conv_filter_grad.c
    runtime/kernel/fp32_grad/conv_input_grad.c
    runtime/kernel/fp32_grad/init_matrix.c
    runtime/kernel/fp32_grad/sparse_softmax_cross_entropy_with_logist.c
)

file(GLOB NET_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.c)

add_library(lenet STATIC ${NET_SRC} ${OP_SRC})
