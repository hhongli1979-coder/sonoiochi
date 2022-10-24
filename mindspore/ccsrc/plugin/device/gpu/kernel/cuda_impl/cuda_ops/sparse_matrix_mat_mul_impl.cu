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

#include <cusparse_v2.h>
#include <complex>
#include <algorithm>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_matrix_mat_mul_impl.cuh"
#include "plugin/device/cpu/kernel/nnacl/op_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

template <typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SparseMatrixMatMul(IndexType *x1_dense_shape, IndexType *x1_batch_pointers,
                                        IndexType *x1_row_pointers, IndexType *x1_col_indices, DataType *x1_values,
                                        DataType *x2_dense, DataType *y_dense, int32_t _x1_nonzero_num,
                                        int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id,
                                        cudaStream_t cuda_stream) {
  // config cusparse data/index type
  cudaDataType_t cusparse_data_type = CUDA_R_32F;
  DataType alpha = 1.0;
  DataType beta = 0.0;
  if (std::is_same<DataType, double>::value) {
    cusparse_data_type = CUDA_R_64F;
  } else if (std::is_same<DataType, Complex<float>>::value) {
    cusparse_data_type = CUDA_C_32F;
  } else if (std::is_same<DataType, Complex<double>>::value) {
    cusparse_data_type = CUDA_C_64F;
  }

  cusparseIndexType_t cusparse_index_type = CUSPARSE_INDEX_32I;
  if (std::is_same<IndexType, int64_t>::value) {
    cusparse_index_type = CUSPARSE_INDEX_64I;
  }

  // config A shape
  IndexType *h_x1_dense_shape = new IndexType[2];
  cudaMemcpy(h_x1_dense_shape, x1_dense_shape, 2 * sizeof(IndexType), cudaMemcpyDeviceToHost);
  int A_num_rows = h_x1_dense_shape[0];
  int A_num_cols = h_x1_dense_shape[1];
  int nonzero_num_A = _x1_nonzero_num;

  // config B shape
  int B_num_rows = _x2_num_rows;
  int B_num_cols = _x2_num_cols;
  int lead_dimension_b = B_num_cols;

  // config C shape
  int C_num_rows = A_num_rows;
  int C_num_cols = B_num_cols;
  int lead_dimension_c = C_num_cols;

  // --------------------------------------------------------------------------
  // CUSPARSE APIs
  cusparseHandle_t handle = NULL;
  cusparseSpMatDescr_t matA;
  cusparseDnMatDescr_t matB, matC;
  void *dBuffer = NULL;
  size_t bufferSize = 0;
  cusparseCreate(&handle);

  // Set stream for cusparse
  cusparseSetStream(handle, cuda_stream);

  // Create sparse matrix A in CSR format
  cusparseCreateCsr(&matA, A_num_rows, A_num_cols, nonzero_num_A, x1_row_pointers, x1_col_indices, x1_values,
                    cusparse_index_type, cusparse_index_type, CUSPARSE_INDEX_BASE_ZERO, cusparse_data_type);

  // Create dense matrix B
  cusparseCreateDnMat(&matB, B_num_rows, B_num_cols, lead_dimension_b, x2_dense, cusparse_data_type,
                      CUSPARSE_ORDER_ROW);

  // Create dense matrix C
  cusparseCreateDnMat(&matC, C_num_rows, C_num_cols, lead_dimension_c, y_dense, cusparse_data_type, CUSPARSE_ORDER_ROW);

  // allocate an external buffer if needed
  cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA,
                          matB, &beta, matC, cusparse_data_type, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize);
  cudaMalloc(&dBuffer, bufferSize);

  // execute SpMM
  cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta,
               matC, cusparse_data_type, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer);
}

template CUDA_LIB_EXPORT void SparseMatrixMatMul<float, int32_t>(int32_t *x1_dense_shape, int32_t *x1_batch_pointers,
                                                                 int32_t *x1_row_pointers, int32_t *x1_col_indices,
                                                                 float *x1_values, float *x2_dense, float *y_dense,
                                                                 int32_t _x1_nonzero_num, int32_t _x2_num_rows,
                                                                 int32_t _x2_num_cols, uint32_t device_id,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<double, int32_t>(int32_t *x1_dense_shape, int32_t *x1_batch_pointers,
                                                                  int32_t *x1_row_pointers, int32_t *x1_col_indices,
                                                                  double *x1_values, double *x2_dense, double *y_dense,
                                                                  int32_t _x1_nonzero_num, int32_t _x2_num_rows,
                                                                  int32_t _x2_num_cols, uint32_t device_id,
                                                                  cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<Complex<float>, int32_t>(
  int32_t *x1_dense_shape, int32_t *x1_batch_pointers, int32_t *x1_row_pointers, int32_t *x1_col_indices,
  Complex<float> *x1_values, Complex<float> *x2_dense, Complex<float> *y_dense, int32_t _x1_nonzero_num,
  int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<Complex<double>, int32_t>(
  int32_t *x1_dense_shape, int32_t *x1_batch_pointers, int32_t *x1_row_pointers, int32_t *x1_col_indices,
  Complex<double> *x1_values, Complex<double> *x2_dense, Complex<double> *y_dense, int32_t _x1_nonzero_num,
  int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<float, int64_t>(int64_t *x1_dense_shape, int64_t *x1_batch_pointers,
                                                                 int64_t *x1_row_pointers, int64_t *x1_col_indices,
                                                                 float *x1_values, float *x2_dense, float *y_dense,
                                                                 int32_t _x1_nonzero_num, int32_t _x2_num_rows,
                                                                 int32_t _x2_num_cols, uint32_t device_id,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<double, int64_t>(int64_t *x1_dense_shape, int64_t *x1_batch_pointers,
                                                                  int64_t *x1_row_pointers, int64_t *x1_col_indices,
                                                                  double *x1_values, double *x2_dense, double *y_dense,
                                                                  int32_t _x1_nonzero_num, int32_t _x2_num_rows,
                                                                  int32_t _x2_num_cols, uint32_t device_id,
                                                                  cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<Complex<float>, int64_t>(
  int64_t *x1_dense_shape, int64_t *x1_batch_pointers, int64_t *x1_row_pointers, int64_t *x1_col_indices,
  Complex<float> *x1_values, Complex<float> *x2_dense, Complex<float> *y_dense, int32_t _x1_nonzero_num,
  int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SparseMatrixMatMul<Complex<double>, int64_t>(
  int64_t *x1_dense_shape, int64_t *x1_batch_pointers, int64_t *x1_row_pointers, int64_t *x1_col_indices,
  Complex<double> *x1_values, Complex<double> *x2_dense, Complex<double> *y_dense, int32_t _x1_nonzero_num,
  int32_t _x2_num_rows, int32_t _x2_num_cols, uint32_t device_id, cudaStream_t cuda_stream);
