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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SPARSE_MATRIX_MAT_MUL_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SPARSE_MATRIX_MAT_MUL_IMPL_CUH_

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

template <typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SparseMatrixMatMul(IndexType *x1_dense_shape, IndexType *x1_batch_pointers,
                                        IndexType *x1_row_pointers, IndexType *x1_col_indices, DataType *x1_values,
                                        DataType *x2_dense, DataType *y_dense, int32_t _x1_nonzero_num,
                                        int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id,
                                        cudaStream_t cuda_stream);

#endif
