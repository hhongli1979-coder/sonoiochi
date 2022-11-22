/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_LUUNPACK_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_LUUNPACK_IMPL_CUH_
#include <Eigen/Dense>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"

template <typename T>
CUDA_LIB_EXPORT void CalTriuAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                                const int64_t LU_row, const int64_t LU_col, T *output,
                                const uint32_t &device_id, cudaStream_t cuda_stream);

template <typename T>
CUDA_LIB_EXPORT void CalTrilAux(const size_t size, const T *input, const int64_t out_row, const int64_t out_col,
                                const int64_t LU_row, const int64_t LU_col, T *output,
                                const uint32_t &device_id, cudaStream_t cuda_stream);

template <typename T, typename S>
CUDA_LIB_EXPORT void TransposeEyeMatrix(T_pivots *LU_pivots_ptr, T *pivots_ptr, T *p_eye, S *final_order,
                        const size_t LU_data_size, const int64_t batch_num, const int64_t LU_pivots_stride,
                        const int64_t LU_data_dim1, const int64_t LU_pivots_dim, const int64_t pivots_stride,
                        const uint32_t &device_id, cudaStream_t cuda_stream);

// template <typename T, typename S>
// CUDA_LIB_EXPORT void CalIndexSelect(S * LU_pivots_ptr, T *pivots_ptr, T *P_eye, S *final_order,
//                              const size_t LU_data_size, const int64_t batch_num, const int64_t Lu_pivots_stride,
//                              const int64_t Lu_data_dim1, const int64_t Lu_pivots_dim, const int64_t pivots_stride,
//                              const uint32_t &device_id, cudaStream_t cuda_stream);

// template <typename T>
// CUDA_LIB_EXPORT void CalTrilAux(const size_t size, const T *input, const int diagonal, const int64_t matrix_row,
//                                 const int64_t matrix_col, T *output, const uint32_t &device_id,
//                                 cudaStream_t cuda_stream);

// template <typename T>
// CUDA_LIB_EXPORT void CalTriuBlock(const int64_t batch_num, T *MiddlePtr, T *U_ptr, const int64_t matrix_size,
//                              const int64_t matrix_width, const int64_t matrix_height, const int64_t U_stride,
//                              const uint32_t &device_id, cudaStream_t cuda_stream);

// template <typename T>
// CUDA_LIB_EXPORT void CalTrilBlock(const int64_t batch_num, T *MiddlePtr, T *L_ptr, const int64_t matrix_size,
//                              const int64_t matrix_width, const int64_t matrix_height, const int64_t L_stride,
//                              const uint32_t &device_id, cudaStream_t cuda_stream);
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_LUUNPACK_IMPL_CUH_
