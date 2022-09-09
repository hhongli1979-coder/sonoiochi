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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/lp_norm_impl.cuh"
#include "cub/cub.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include "plugin/device/cpu/kernel/nnacl/op_base.h"

constexpr size_t kTensorMaxShapeDim = 8;
constexpr size_t kTensorMaxHalfDim = kTensorMaxShapeDim / 2;
constexpr size_t kLpNormReduceSizeThreshold = 1024;
using uint = unsigned int;

struct TensorInfos {
  uint shape[kTensorMaxHalfDim];
  uint stride[kTensorMaxHalfDim];
  uint size{0};
  explicit TensorInfos(const std::vector<std::pair<size_t, size_t>> &info) {
    size = static_cast<uint>(info.size());
    assert(size <= kTensorMaxHalfDim);
    for (size_t i = 0; i < info.size(); i++) {
      stride[i] = static_cast<uint>(info[i].first);
      shape[i] = static_cast<uint>(info[i].second);
    }
  }
};

__device__ __forceinline__ uint GetMapIdx(size_t idx, const struct TensorInfos &info) {
  uint map_idx = 0;
  for (uint i = 0; i < kTensorMaxHalfDim; i++) {
    if (i >= info.size) {
      break;
    }
    uint div = idx / info.shape[i];
    uint mod = idx % info.shape[i];
    map_idx += mod * info.stride[i];
    idx = div;
  }
  return map_idx;
}

template <typename T>
__device__ __forceinline__ T BeforeReduce(T x, float p) {
  T abs_x = x >= T(0) ? x : -x;
  return pow(abs_x, p);
}

template <typename T>
__device__ __forceinline__ T AfterReduce(T x, float p_inv) {
  return pow(x, p_inv);
}

template <typename T, uint BlockSize, uint WarpSize>
__global__ void WarpReduceKernel(const T *input, T *output, size_t batch_size, size_t reduce_size, float p, float p_inv,
                                 struct TensorInfos batch, struct TensorInfos reduce) {
  typedef cub::WarpReduce<T> WarpReduce;
  __shared__ typename WarpReduce::TempStorage temp_storage[BlockSize / WarpSize];
  for (size_t bid = blockIdx.x; bid < batch_size; bid += gridDim.x) {
    uint batch_idx = bid * blockDim.y + threadIdx.y;
    bool is_x_valid = batch_idx < batch_size;
    uint reduce_times = UP_DIV(reduce_size, WarpSize);
    T reduce_result = 0;
    for (uint i = 0; i < reduce_times; i++) {
      uint reduce_idx = threadIdx.x + i * WarpSize;
      bool is_y_valid = reduce_idx < reduce_size;
      uint physical_idx = is_x_valid && is_y_valid ? GetMapIdx(batch_idx, batch) + GetMapIdx(reduce_idx, reduce) : 0;
      T thread_data = is_x_valid && is_y_valid ? BeforeReduce(input[physical_idx], p) : T(0);
      T aggregate = is_x_valid ? WarpReduce(temp_storage[threadIdx.y]).Sum(thread_data) : T(0);
      if (is_x_valid && threadIdx.x == 0) {
        reduce_result += aggregate;
      }
    }
    if (is_x_valid && threadIdx.x == 0) {
      output[batch_idx] = AfterReduce(reduce_result, p_inv);
    }
  }
}

template <typename T>
CUDA_LIB_EXPORT void LpNorm(const T *input, size_t input_num, T *output, size_t output_num, float p, float eps,
                            const std::vector<std::pair<size_t, size_t>> &batch_info,
                            const std::vector<std::pair<size_t, size_t>> &reduce_info, const uint32_t &device_id,
                            cudaStream_t cuda_stream) {
  struct TensorInfos bi(batch_info);
  struct TensorInfos ri(reduce_info);
  constexpr uint block_size = 512;
  constexpr uint wrap_size = 32;
  constexpr uint input_vec_threshold = 128;
  constexpr uint input_vec_size = 4;
  constexpr uint output_vec_size = 4;
  float p_inv = 1 / p;
  uint reduce_size = static_cast<uint>(input_num / output_num);
  uint batch_size = static_cast<uint>(output_num);

  // There are two vectorized cases:
  // case 1: vectorized input when:
  //         (1) number of reduce dimension is innermost and contiguous;
  //         (2) reduce size is greater than fixed threshold;
  // case 2: vectorized output when output can be vectorized.

  if ((reduce_info.empty() || (reduce_info.size() == 1 && reduce_info[0].first == 1)) &&
      reduce_size > input_vec_threshold) {
    // case 1
  } else {

  }
  dim3 block = {wrap_size, block_size / wrap_size};
  dim3 grid = {UP_DIV(batch_size, block.y)};
  WarpReduceKernel<T, block_size, wrap_size>
    <<<grid, block, 0, cuda_stream>>>(input, output, batch_size, reduce_size, p, p_inv, bi, ri);
}

template CUDA_LIB_EXPORT void LpNorm<float>(const float *input, size_t input_num, float *output, size_t output_num,
                                            float p, float eps, const std::vector<std::pair<size_t, size_t>> &batch,
                                            const std::vector<std::pair<size_t, size_t>> &reduce,
                                            const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void LpNorm<half>(const half *input, size_t input_num, half *output, size_t output_num,
                                           float p, float eps, const std::vector<std::pair<size_t, size_t>> &batch,
                                           const std::vector<std::pair<size_t, size_t>> &reduce,
                                           const uint32_t &device_id, cudaStream_t cuda_stream);
