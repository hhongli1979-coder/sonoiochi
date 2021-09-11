#ifndef MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_TENSORPROD_IMPL_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_TENSORPROD_IMPL_H_

#include "runtime/device/gpu/cuda_common.h"
template <typename T>
void TensorProd(const size_t &f_num, const size_t &b_num, const size_t &a_num, const T* x, T* y, cudaStream_t stream);
#endif