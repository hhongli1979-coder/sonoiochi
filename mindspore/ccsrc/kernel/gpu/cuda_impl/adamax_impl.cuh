#ifndef MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_ADAMAXIMPL_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_ADAMAXIMPL_H_

#include "device/gpu/cuda_common.h"
template <typename T>
void AdamaxUpdateVariable(const size_t size, T *variable, T *accumulation1, T *accumulation2,  T *learning_rate,  T *beta1,  T *beta2,  T *gradient,  T *step,
                           cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_ADAMAXIMPL_H_