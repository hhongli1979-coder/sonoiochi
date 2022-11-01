#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SPARSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SPARSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"


template <typename S>
void CallSparseToDense1(const int64_t *indices, const S *vals, const int num_elems, const int num_vals,
                       const int64_t *output_shape, const int ndims, S *output, const uint32_t &device_id,
                       cudaStream_t cuda_stream);

template <typename S>                    
CUDA_LIB_EXPORT int64_t CalSparseToSparseSetOperation(S *x_1_ptr,  S *x_2_ptr, int64_t *y_indices_ptr, S *y_values_ptr,
                                    int64_t *y_shape_ptr, size_t groupshape, S * intermediate_res,
                                    size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
                                    size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id,
                                    cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SPARSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
