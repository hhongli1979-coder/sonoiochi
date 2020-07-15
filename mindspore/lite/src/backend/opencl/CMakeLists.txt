set(OPENCL_KERNEL_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/subgraph_opencl_kernel.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/arithmetic.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/convolution.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/depthwise_conv2d.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/max_pooling2d.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/matmul.cc
    )
