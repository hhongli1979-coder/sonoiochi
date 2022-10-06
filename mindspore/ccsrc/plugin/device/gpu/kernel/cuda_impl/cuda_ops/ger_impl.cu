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

#include "ger_impl.cuh"

template <typename T>
__global__ void Ger(const size_t size, const T *row_input, const T *col_input, const size_t matrix_row,
                    const size_t matrix_col, T *output) {
  DynamicSharedMem<T> shared_mem;
  int matrix_size = matrix_row * matrix_col;
  printf("matrix_row%d\n",matrix_row);
  printf("matrix_col%d\n",matrix_col);
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < matrix_row; i += blockDim.x * gridDim.x) {
    shared_mem.addr()[i] = static_cast<T>(col_input[i]);
    printf("row %d ===%f", i, shared_mem.addr()[i]);
  }
  __syncthreads();

  for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < matrix_col; j += blockDim.x * gridDim.x) {
    shared_mem.addr()[j+matrix_row] = static_cast<T>(row_input[j]);
    printf("col %d ===%f", j, shared_mem.addr()[j+matrix_row]);
  }
  __syncthreads();

  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    size_t batchIdx = pos / (matrix_size);
    size_t row = (pos - batchIdx * matrix_size) / matrix_col;
    size_t col = (pos - batchIdx * matrix_size) % matrix_col;
    output[pos] = static_cast<T>(shared_mem.addr()[row] * shared_mem.addr()[col+matrix_row]);
    printf("output %d ===,%f ======row %d= %f ====== col %d= %f \n",pos, output[pos], row, shared_mem.addr()[row],
                                                         col, shared_mem.addr()[col+matrix_row]);
  }
  return;
}

template <typename T>
void CalGer(const size_t size, const T *row_input, const T *col_input, const size_t matrix_row, const size_t matrix_col,
            T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  int share_mem_size = (matrix_row + matrix_col) * sizeof(T);
  size_t block_size = size + matrix_row + matrix_col;
  Ger<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), size, cuda_stream>>>(size, row_input,
                                                                        col_input, matrix_row, matrix_col, output);
  return;
}

template
CUDA_LIB_EXPORT void CalGer<half>(const size_t size, const half *row_input, const half *col_input,
                                  const size_t matrix_row, const size_t matrix_col, half *output,
                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalGer<float>(const size_t size, const float *row_input, const float *col_input,
                                   const size_t matrix_row, const size_t matrix_col, float *output,
                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalGer<double>(const size_t size, const double *row_input, const double *col_input,
                                    const size_t matrix_row, const size_t matrix_col, double *output,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);

