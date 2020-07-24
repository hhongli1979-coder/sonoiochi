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

#include "backend/kernel_compiler/gpu/cuda_impl/random_choice_with_mask_impl.cuh"
#include <algorithm>

int RCWM_RoundUpPower2(int v) {
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v++;
  return v;
}

template <typename T>
__inline__ __device__ void Swap(T *lhs, T *rhs) {
  T tmp = lhs[0];
  lhs[0] = rhs[0];
  rhs[0] = tmp;
}

template <typename T, typename S>
__global__ void Reshape2Index(const int input_size, const int input_shape_size, const int d1, const int d2,
                              const int d3, const int d4, const int d5, const T *input, S *output_index) {
  int pos_array[5];
  int index_pos;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (input_size); pos += blockDim.x * gridDim.x) {
    pos_array[0] = pos / (d2 * d3 * d4 * d5) % d1;
    pos_array[1] = pos / (d3 * d4 * d5) % d2;
    pos_array[2] = pos / (d4 * d5) % d3;
    pos_array[3] = pos / (d5) % d4;
    pos_array[4] = pos % d5;
    // pass mask
    // output_mask[pos] = input[pos];
    // pass index
    index_pos = pos * input_shape_size;
    if (input[pos] == false) {
      for (int i = 0; i < 5; i++) {
        output_index[index_pos++] = 0;
      }
    } else {
      for (int i = 5 - input_shape_size; i < 5; i++) {
        output_index[index_pos++] = pos_array[i];
      }
    }
  }
}

template <typename T, typename S>
__global__ void Sort(const int input_size, const int ceil_power2, const T *input, T *mask_buff, S *index_rank_buff) {
  extern __shared__ T shared_mem[];
  T *mask_array = shared_mem;
  S *index_rank_array = reinterpret_cast<S *>(mask_array + ceil_power2);
  if (mask_buff != nullptr && index_rank_buff != nullptr) {
    mask_array = mask_buff;
    index_rank_array = index_rank_buff;
  }
  for (int i = threadIdx.x; i < ceil_power2; i += blockDim.x) {
    mask_array[i] = (i < input_size) ? input[i] : 0;
    index_rank_array[i] = i;
  }
  __syncthreads();
  for (size_t i = 2; i <= ceil_power2; i <<= 1) {
    for (size_t j = (i >> 1); j > 0; j >>= 1) {
      for (size_t tid = threadIdx.x; tid < ceil_power2; tid += blockDim.x) {
        size_t tid_comp = tid ^ j;
        if (tid_comp > tid) {
          if ((tid & i) == 0) {
            if (mask_array[tid] == false && mask_array[tid_comp] == true) {
              Swap(&mask_array[tid], &mask_array[tid_comp]);
              Swap(&index_rank_array[tid], &index_rank_array[tid_comp]);
            }
          } else {
            if (mask_array[tid] == true && mask_array[tid_comp] == false) {
              Swap(&mask_array[tid], &mask_array[tid_comp]);
              Swap(&index_rank_array[tid], &index_rank_array[tid_comp]);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

template <typename T, typename S>
__global__ void Copy(const int input_size, const int input_shape_size, S *output_index, T *output_mask, S *index_buff,
                     T *mask_buff, S *index_rank_buff) {
  int index_pos;
  int index_rank_pos;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (input_size); pos += blockDim.x * gridDim.x) {
    index_pos = pos * input_shape_size;
    index_rank_pos = index_rank_buff[pos];
    // pass mask
    output_mask[pos] = mask_buff[pos];
    // pass indices
    for (int i = 0; i < input_shape_size; i++) {
      output_index[index_pos + i] = index_buff[index_rank_pos + i];
    }
  }
}

template <typename T, typename S>
void CalRandomChoiceWithMask(const int &input_size, const int &input_shape_size, const int &d1, const int &d2,
                             const int &d3, const int &d4, const int &d5, const int &seedc, const int &count,
                             const T *input, S *output_index, T *output_mask, S *index_buff, T *mask_buff,
                             S *index_rank_buff, cudaStream_t stream) {
  int ceil_power2 = RCWM_RoundUpPower2(input_size);
  int shared_mem = (mask_buff == nullptr) ? ceil_power2 * (sizeof(T) + sizeof(S)) : 0;
  int thread = std::min(ceil_power2, GET_THREADS);
  // Reshape2Index<<<GET_BLOCKS(input_size), GET_THREADS, 0, stream>>>(input_size, input_shape_size, d1, d2, d3, d4,
  // d5,
  //                                                                  input, output_index);
  Reshape2Index<<<GET_BLOCKS(input_size), GET_THREADS, 0, stream>>>(input_size, input_shape_size, d1, d2, d3, d4, d5,
                                                                    input, index_buff);
  Sort<<<1, thread, shared_mem, stream>>>(input_size, ceil_power2, input, mask_buff, index_rank_buff);
  // Copy input_size of value to output
  Copy<<<GET_BLOCKS(input_size), GET_THREADS, 0, stream>>>(input_size, input_shape_size, output_index, output_mask,
                                                           index_buff, mask_buff, index_rank_buff);
  // sort all numbers
  // BitonicSortTF<<<1, thread, shared_mem, stream>>>
}

template void CalRandomChoiceWithMask(const int &input_size, const int &input_shape_size, const int &d1, const int &d2,
                                      const int &d3, const int &d4, const int &d5, const int &seedc, const int &count,
                                      const bool *input, int *output_index, bool *output_mask, int *index_buff,
                                      bool *mask_buff, int *index_rank_buff, cudaStream_t stream);
