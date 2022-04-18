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

#include "fused_masked_softmax_impl.cuh"
#include <limits>
#include "include/cuda_fp16.h"
#define MAX_PACK_SIZE 32

template <typename T, int Len>
__device__ __inline__ void v_mov(T *dst, const T *src) {
  for (size_t i = 0; i < Len; i++) {
    dst[i] = src[i];
  }
}

template <typename T>
__device__ __inline__ T exp_dispatch(T x) {
  return exp(x);
}

template <>
__device__ __inline__ half exp_dispatch<half>(half x) {
  return hexp(x);
}

template <typename T>
struct Add {
  __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct Max {
  __device__ __forceinline__ T operator()(T a, T b) const { return a < b ? b : a; }
};

template <typename DataType, int PACK_BATCH, int PACK_SIZE, template <typename> class Op>
__device__ __forceinline__ void pack_reduce(DataType *sum) {
  Op<DataType> r;
#pragma unroll
  for (int offset = PACK_SIZE / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int i = 0; i < PACK_BATCH; ++i) {
      DataType b = __shfl_xor_sync(0xffffffff, sum[i], offset, PACK_SIZE);
      sum[i] = r(sum[i], b);
    }
  }
}

template <typename input_t, typename mask_t, int ceil_log2_len>
__global__ void masked_softmax_forward_dispatch(input_t *dst, const input_t *src, const mask_t *mask,
                                                int wrapped_batch_size, int element_num, int pad_batches) {
  constexpr int power_two_len = 1 << ceil_log2_len;
  constexpr int PACK_SIZE = (power_two_len < MAX_PACK_SIZE) ? power_two_len : MAX_PACK_SIZE;
  constexpr int PACK_ITERATIONS = power_two_len / PACK_SIZE;
  constexpr int PACK_BATCH = (power_two_len <= 128) ? 2 : 1;
  constexpr int ELEMENTS_PER_PACK = (PACK_ITERATIONS < 4) ? 1 : 4;

  int batch_offset =
    (blockDim.y * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) + threadIdx.y) * PACK_BATCH;
  int pad_batch_offset = 0;
  if (pad_batches != 1) {  // bert style
    pad_batch_offset = (blockDim.y * (blockIdx.x + gridDim.x * blockIdx.z) + threadIdx.y) * PACK_BATCH;
  } else {  // gpt2 style
    pad_batch_offset = (blockDim.y * blockIdx.x + threadIdx.y) * PACK_BATCH;
  }

  int local_batches = wrapped_batch_size - batch_offset;
  if (local_batches > PACK_BATCH) {
    local_batches = PACK_BATCH;
  }
  int loc_idx = threadIdx.x;

  src += batch_offset * element_num + ELEMENTS_PER_PACK * loc_idx;
  dst += batch_offset * element_num + ELEMENTS_PER_PACK * loc_idx;
  mask += pad_batch_offset * element_num + ELEMENTS_PER_PACK * loc_idx;

  // global memory to shared memory
  input_t elements[PACK_BATCH][PACK_ITERATIONS];
  input_t temp_data[ELEMENTS_PER_PACK];
  mask_t temp_mask[ELEMENTS_PER_PACK];
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    int batch_element_count = (i >= local_batches) ? 0 : element_num;

#pragma unroll
    for (int it = 0; it < PACK_ITERATIONS; it += ELEMENTS_PER_PACK) {
      int element_idx = ELEMENTS_PER_PACK * loc_idx + it * PACK_SIZE;

      if (element_idx < batch_element_count) {
        int itr_idx = i * element_num + it * PACK_SIZE;
        v_mov<input_t, ELEMENTS_PER_PACK>(temp_data, src + itr_idx);
        v_mov<mask_t, ELEMENTS_PER_PACK>(temp_mask, mask + itr_idx);

#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          if (temp_mask[element] != 1) {
            elements[i][it + element] = temp_data[element];
          } else {
            elements[i][it + element] = -10000.0;
          }
        }
      } else {
#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          elements[i][it + element] = -std::numeric_limits<input_t>::infinity();
        }
      }
    }
  }

  // compute row_max
  input_t row_max[PACK_BATCH];
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    row_max[i] = elements[i][0];
#pragma unroll
    for (int it = 1; it < PACK_ITERATIONS; ++it) {
      row_max[i] = (row_max[i] > elements[i][it]) ? row_max[i] : elements[i][it];
    }
  }
  pack_reduce<input_t, PACK_BATCH, PACK_SIZE, Max>(row_max);

  input_t sum[PACK_BATCH]{0.0f};
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
#pragma unroll
    for (int it = 0; it < PACK_ITERATIONS; ++it) {
      elements[i][it] = exp_dispatch((elements[i][it] - row_max[i]));
      sum[i] += elements[i][it];
    }
  }
  pack_reduce<input_t, PACK_BATCH, PACK_SIZE, Add>(sum);

  // store result
  input_t out[ELEMENTS_PER_PACK];
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    if (i >= local_batches) break;
#pragma unroll
    for (int it = 0; it < PACK_ITERATIONS; it += ELEMENTS_PER_PACK) {
      int element_idx = ELEMENTS_PER_PACK * loc_idx + it * PACK_SIZE;
      if (element_idx < element_num) {
#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          out[element] = elements[i][it + element] / sum[i];
        }
        v_mov<input_t, ELEMENTS_PER_PACK>(dst + i * element_num + it * PACK_SIZE, out);
      } else {
        break;
      }
    }
  }
}

int log2_ceil(int value) {
  int log2_value = 0;
  while ((1 << log2_value) < value) ++log2_value;
  return log2_value;
}

int get_batch_per_block(int height, int width, int batches, int channels) {
  int ceil_log2_len = log2_ceil(width);
  const int power_two_len = 1 << ceil_log2_len;

  int pack_size = (power_two_len < MAX_PACK_SIZE) ? power_two_len : MAX_PACK_SIZE;
  int batches_per_pack = (power_two_len <= 128) ? 2 : 1;

  constexpr int threads_per_block = 128;
  int packs_per_block = (threads_per_block / pack_size);
  int batches_per_block = packs_per_block * batches_per_pack;

  return batches_per_block;
}

template <typename input_t, typename mask_t>
void masked_softmax_forward(input_t *dst, const input_t *src, const mask_t *mask, int height, int width, int batches,
                            int channels, int pad_batches, cudaStream_t custream) {
  if (width == 0) {
    return;
  } else {
    int ceil_log2_len = log2_ceil(width);
    const int power_two_len = 1 << ceil_log2_len;
    int batch_count = batches * channels * height;

    // This value must match the PACK_SIZE constexpr value computed inside softmax_pack_forward.
    int pack_size = (power_two_len < MAX_PACK_SIZE) ? power_two_len : MAX_PACK_SIZE;

    // This value must match the PACK_BATCH constexpr value computed inside softmax_pack_forward.
    int batches_per_pack = (power_two_len <= 128) ? 2 : 1;

    // use 128 threads per block to maximimize gpu utilization
    constexpr int threads_per_block = 128;

    int packs_per_block = (threads_per_block / pack_size);
    int batches_per_block = packs_per_block * batches_per_pack;
    dim3 blocks(height / batches_per_block, channels, batches);
    dim3 threads(pack_size, packs_per_block, 1);
    // Launch code would be more elegant if C++ supported FOR CONSTEXPR
    switch (ceil_log2_len) {
      case 0:  // 1
        masked_softmax_forward_dispatch<input_t, mask_t, 0>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 1:  // 2
        masked_softmax_forward_dispatch<input_t, mask_t, 1>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 2:  // 4
        masked_softmax_forward_dispatch<input_t, mask_t, 2>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 3:  // 8
        masked_softmax_forward_dispatch<input_t, mask_t, 3>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 4:  // 16
        masked_softmax_forward_dispatch<input_t, mask_t, 4>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 5:  // 32
        masked_softmax_forward_dispatch<input_t, mask_t, 5>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 6:  // 64
        masked_softmax_forward_dispatch<input_t, mask_t, 6>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 7:  // 128
        masked_softmax_forward_dispatch<input_t, mask_t, 7>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 8:  // 256
        masked_softmax_forward_dispatch<input_t, mask_t, 8>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 9:  // 512
        masked_softmax_forward_dispatch<input_t, mask_t, 9>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 10:  // 1024
        masked_softmax_forward_dispatch<input_t, mask_t, 10>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 11:  // 2048
        masked_softmax_forward_dispatch<input_t, mask_t, 11>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      case 12:  // 4096
        masked_softmax_forward_dispatch<input_t, mask_t, 12>
          <<<blocks, threads, 0, custream>>>(dst, src, mask, batch_count, width, pad_batches);
        break;
      default:
        break;
    }
  }
}

template <typename input_t, int ceil_log2_len>
__global__ void masked_softmax_backward_dispatch(input_t *grad_input, input_t *grad_output, const input_t *output,
                                                 int wrapped_batch_size, int element_num) {
  constexpr int power_two_len = 1 << ceil_log2_len;
  constexpr int PACK_SIZE = (power_two_len < MAX_PACK_SIZE) ? power_two_len : MAX_PACK_SIZE;
  constexpr int PACK_ITERATIONS = power_two_len / PACK_SIZE;
  constexpr int PACK_BATCH = (power_two_len <= 128) ? 2 : 1;
  constexpr int ELEMENTS_PER_PACK = (PACK_ITERATIONS < 4) ? 1 : 4;

  int batch_offset = (blockDim.y * blockIdx.x + threadIdx.y) * PACK_BATCH;

  int local_batches = wrapped_batch_size - batch_offset;
  if (local_batches > PACK_BATCH) local_batches = PACK_BATCH;

  int loc_idx = threadIdx.x;

  int thread_offset = batch_offset * element_num + ELEMENTS_PER_PACK * loc_idx;
  grad_output += thread_offset;
  output += thread_offset;
  grad_input += thread_offset;

  // load data from global memory
  input_t grad_shared[PACK_BATCH][PACK_ITERATIONS]{0.0f};
  input_t output_reg[PACK_BATCH][PACK_ITERATIONS]{0.0f};
  input_t temp_grad[ELEMENTS_PER_PACK];
  input_t temp_output[ELEMENTS_PER_PACK];
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    int batch_element_count = (i >= local_batches) ? 0 : element_num;

#pragma unroll
    for (int it = 0; it < PACK_ITERATIONS; it += ELEMENTS_PER_PACK) {
      int element_idx = ELEMENTS_PER_PACK * loc_idx + it * PACK_SIZE;
      if (element_idx < batch_element_count) {
        v_mov<input_t, ELEMENTS_PER_PACK>(temp_grad, grad_output + i * element_num + it * PACK_SIZE);
        v_mov<input_t, ELEMENTS_PER_PACK>(temp_output, output + i * element_num + it * PACK_SIZE);

#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          output_reg[i][it + element] = temp_output[element];
        }
#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          grad_shared[i][it + element] = temp_grad[element] * output_reg[i][it + element];
        }
      }
    }
  }

  input_t sum[PACK_BATCH];
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    sum[i] = grad_shared[i][0];
#pragma unroll
    for (int it = 1; it < PACK_ITERATIONS; ++it) {
      sum[i] += grad_shared[i][it];
    }
  }
  pack_reduce<input_t, PACK_BATCH, PACK_SIZE, Add>(sum);

// store result
#pragma unroll
  for (int i = 0; i < PACK_BATCH; ++i) {
    if (i >= local_batches) break;
#pragma unroll
    for (int it = 0; it < PACK_ITERATIONS; it += ELEMENTS_PER_PACK) {
      int element_idx = ELEMENTS_PER_PACK * loc_idx + it * PACK_SIZE;
      if (element_idx < element_num) {
        // compute gradients
        input_t out[ELEMENTS_PER_PACK];
#pragma unroll
        for (int element = 0; element < ELEMENTS_PER_PACK; ++element) {
          out[element] = ((grad_shared[i][it + element] - output_reg[i][it + element] * sum[i]));
        }
        v_mov<input_t, ELEMENTS_PER_PACK>(grad_input + i * element_num + it * PACK_SIZE, out);
      }
    }
  }
}

template <typename input_t>
CUDA_LIB_EXPORT void masked_softmax_backward(input_t *grad_input, input_t *grad_output, const input_t *output,
                                             int height, int width, int batches, int channels, cudaStream_t custream) {
  if (width == 0) {
    return;
  } else {
    int ceil_log2_len = log2_ceil(width);
    const int power_two_len = 1 << ceil_log2_len;
    int batch_count = batches * channels * height;

    // This value must match the PACK_SIZE constexpr value computed inside softmax_pack_backward.
    int pack_size = (power_two_len < MAX_PACK_SIZE) ? power_two_len : MAX_PACK_SIZE;

    // This value must match the PACK_BATCH constexpr value computed inside softmax_pack_backward.
    int batches_per_pack = (power_two_len <= 128) ? 2 : 1;

    // use 128 threads per block to maximimize gpu utilization
    constexpr int threads_per_block = 128;

    int packs_per_block = (threads_per_block / pack_size);
    int batches_per_block = packs_per_block * batches_per_pack;
    int blocks = batch_count / batches_per_block;
    dim3 threads(pack_size, packs_per_block, 1);
    // Launch code would be more elegant if C++ supported FOR CONSTEXPR
    switch (ceil_log2_len) {
      case 0:  // 1
        masked_softmax_backward_dispatch<input_t, 0>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 1:  // 2
        masked_softmax_backward_dispatch<input_t, 1>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 2:  // 4
        masked_softmax_backward_dispatch<input_t, 2>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 3:  // 8
        masked_softmax_backward_dispatch<input_t, 3>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 4:  // 16
        masked_softmax_backward_dispatch<input_t, 4>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 5:  // 32
        masked_softmax_backward_dispatch<input_t, 5>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 6:  // 64
        masked_softmax_backward_dispatch<input_t, 6>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 7:  // 128
        masked_softmax_backward_dispatch<input_t, 7>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 8:  // 256
        masked_softmax_backward_dispatch<input_t, 8>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 9:  // 512
        masked_softmax_backward_dispatch<input_t, 9>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 10:  // 1024
        masked_softmax_backward_dispatch<input_t, 10>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 11:  // 2048
        masked_softmax_backward_dispatch<input_t, 11>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;
      case 12:  // 4096
        masked_softmax_backward_dispatch<input_t, 12>
          <<<blocks, threads, 0, custream>>>(grad_input, grad_output, output, batch_count, width);
        break;

      default:
        break;
    }
  }
}

template CUDA_LIB_EXPORT void masked_softmax_forward<float, uint8_t>(float *dst, const float *src, const uint8_t *mask,
                                                                     int height, int width, int batches, int channels,
                                                                     int pad_batches, cudaStream_t custream);

template CUDA_LIB_EXPORT void masked_softmax_forward<half, uint8_t>(half *dst, const half *src, const uint8_t *mask,
                                                                    int height, int width, int batches, int channels,
                                                                    int pad_batches, cudaStream_t custream);

template CUDA_LIB_EXPORT void masked_softmax_forward<float, float>(float *dst, const float *src, const float *mask,
                                                                   int height, int width, int batches, int channels,
                                                                   int pad_batches, cudaStream_t custream);

template CUDA_LIB_EXPORT void masked_softmax_forward<half, float>(half *dst, const half *src, const float *mask,
                                                                  int height, int width, int batches, int channels,
                                                                  int pad_batches, cudaStream_t custream);

template CUDA_LIB_EXPORT void masked_softmax_backward<float>(float *grad_input, float *grad_output, const float *output,
                                                             int height, int width, int batches, int channels,
                                                             cudaStream_t custream);

template CUDA_LIB_EXPORT void masked_softmax_backward<half>(half *grad_input, half *grad_output, const half *output,
                                                            int height, int width, int batches, int channels,
                                                            cudaStream_t custream);
