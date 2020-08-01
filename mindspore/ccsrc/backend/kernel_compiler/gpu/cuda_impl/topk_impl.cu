/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/gpu/cuda_impl/topk_impl.cuh"
#include <algorithm>

template <typename T>
__inline__ __device__ void Swap(T *lhs, T *rhs) {
  T tmp = lhs[0];
  lhs[0] = rhs[0];
  rhs[0] = tmp;
}

template <typename T, typename S>
__global__ void TopkOddEvenKernel(const int outer, const int inner, const T *input, const S *k, T *output, S *indices,
                                  T *data_buff, S *index_buff) {
  // default: sort with share memory
  DynamicSharedMem<T> share_mem;
  T *data_arr = share_mem.addr();
  S *index_arr = reinterpret_cast<S *>(data_arr + inner);
  // sort with RAM
  if (data_buff != nullptr && index_buff != nullptr) {
    data_arr = data_buff + blockIdx.x * inner;
    index_arr = index_buff + blockIdx.x * inner;
  }

  for (int i = threadIdx.x; i < inner; i += blockDim.x) {
    data_arr[i] = input[blockIdx.x * inner + i];
    index_arr[i] = i;
  }
  __syncthreads();

  for (int loop = 0; loop < inner; loop++) {
    for (int tid = threadIdx.x; tid < inner / 2; tid += blockDim.x) {
      int odd = loop % 2;
      S lhs = 2 * tid + odd;
      S rhs = lhs + 1;
      if (rhs < inner && data_arr[lhs] < data_arr[rhs]) {
        Swap(&data_arr[lhs], &data_arr[rhs]);
        Swap(&index_arr[lhs], &index_arr[rhs]);
      }
    }
    __syncthreads();
  }

  for (size_t tid = threadIdx.x; tid < k[0]; tid += blockDim.x) {
    output[blockIdx.x * k[0] + tid] = data_arr[tid];
    indices[blockIdx.x * k[0] + tid] = index_arr[tid];
  }
}

template <typename T, typename S>
void TopK(const int &outer, const int &inner, const T *input, const S *k, T *output, S *indices, T *data_buff,
          S *index_buff, cudaStream_t stream) {
  int share_mem = (data_buff == nullptr) ? inner * (sizeof(T) + sizeof(S)) : 0;
  int thread = std::min(inner / 2, GET_THREADS);
  TopkOddEvenKernel<<<outer, thread, share_mem, stream>>>(outer, inner, input, k, output, indices, data_buff,
                                                          index_buff);
}

template <typename T, typename S>
__global__ void SortByKeyKernel(const int outer, const int inner, T *input, S *indices, T *data_buff, S *index_buff) {
  // default: sort with share memory
  DynamicSharedMem<T> share_mem;
  T *data_arr = share_mem.addr();
  S *index_arr = reinterpret_cast<S *>(data_arr + inner);
  // sort with RAM
  if (data_buff != nullptr && index_buff != nullptr) {
    data_arr = data_buff + blockIdx.x * inner;
    index_arr = index_buff + blockIdx.x * inner;
  }

  for (int i = threadIdx.x; i < inner; i += blockDim.x) {
    data_arr[i] = input[blockIdx.x * inner + i];
    index_arr[i] = indices[blockIdx.x * inner + i];
  }
  __syncthreads();

  for (int loop = 0; loop < inner; loop++) {
    for (int tid = threadIdx.x; tid < inner / 2; tid += blockDim.x) {
      int odd = loop % 2;
      S lhs = 2 * tid + odd;
      S rhs = lhs + 1;
      if (rhs < inner && index_arr[lhs] > index_arr[rhs]) {
        Swap(&data_arr[lhs], &data_arr[rhs]);
        Swap(&index_arr[lhs], &index_arr[rhs]);
      }
    }
    __syncthreads();
  }

  for (size_t tid = threadIdx.x; tid < inner; tid += blockDim.x) {
    input[blockIdx.x * inner + tid] = data_arr[tid];
    indices[blockIdx.x * inner + tid] = index_arr[tid];
  }
}

template <typename T, typename S>
void SortByKey(const int &outer, const int &inner, T *input, S *indices, T *data_buff, S *index_buff,
               cudaStream_t stream) {
  size_t share_mem = inner * (sizeof(T) + sizeof(S));
  if (share_mem > SHARED_MEM_PER_BLOCK) {
    share_mem = 0;
  } else {
    data_buff = nullptr;
    index_buff = nullptr;
  }
  int thread = std::min(inner / 2, GET_THREADS);
  SortByKeyKernel<<<outer, thread, share_mem, stream>>>(outer, inner, input, indices, data_buff, index_buff);
}

template void TopK(const int &outer, const int &inner, const float *input, const int *k, float *output, int *indices,
                   float *data_buff, int *index_buff, cudaStream_t stream);
template void TopK(const int &outer, const int &inner, const half *input, const int *k, half *output, int *indices,
                   half *data_buff, int *index_buff, cudaStream_t stream);

template void SortByKey(const int &outer, const int &inner, float *input, int *indices, float *data_buff,
                        int *index_buff, cudaStream_t stream);
template void SortByKey(const int &outer, const int &inner, half *input, int *indices, half *data_buff, int *index_buff,
                        cudaStream_t stream);
