#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_MULTINOMIAL_WITH_REPLACEMENT_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_MULTINOMIAL_WITH_REPLACEMENT_IMPL_CUH_    
#include <curand_kernel.h>  
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h" 


CUDA_LIB_EXPORT void InitWRandState(int seed, int num, curandState *state, const uint32_t &device_id, cudaStream_t stream);

template <typename T>
CUDA_LIB_EXPORT void MultinomialWithReplacement(int row, int col, T *probs, curandState *rand_state, int64_t num_sample, int64_t *output, const uint32_t &device_id, cudaStream_t stream);

template <typename T>
CUDA_LIB_EXPORT void CheckNonNeg(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t stream);
template <typename T>
CUDA_LIB_EXPORT void CheckZero(const size_t distributions, const size_t categories, const T *input, T *output,
                               const uint32_t &device_id, cudaStream_t stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_MULTINOMIAL_WITH_REPLACEMENT_IMPL_CUH_