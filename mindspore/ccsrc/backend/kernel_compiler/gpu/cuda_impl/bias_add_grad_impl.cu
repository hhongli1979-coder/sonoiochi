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

#include <algorithm>
#include <limits>
#include "runtime/device/gpu/cuda_common.h"
#include "include/cuda_fp16.h"
#include "backend/kernel_compiler/gpu/cuda_impl/bias_add_grad_impl.cuh"

const int kWarpGroup = 4;
const int kWarpSize = 32;
const int kBlockSize = 512;
const int kGroupSize = kWarpGroup * kWarpSize;
const int kNumWarps = kBlockSize / kWarpSize;

template <typename T>
struct HybridAggregateOp {
  static inline __device__ void aggregate(T *dst, T src) { *dst += src; }
};

template <typename T>
__global__ void WarpGroupAggregate(int outer_size, int bound, int inner_size, const T *input, T *output, T init_K) {
  __shared__ T shared_K[kNumWarps];

  const int N = outer_size * inner_size;
  for (int t_idx = blockIdx.x * blockDim.x + threadIdx.x; t_idx < kGroupSize * bound; t_idx += blockDim.x * gridDim.x) {
    int bound_id = t_idx / kGroupSize;

    int groupId = threadIdx.x / kGroupSize;
    int tgId = threadIdx.x % kGroupSize;
    int warpId = threadIdx.x / kWarpSize;
    int laneId = threadIdx.x % kWarpSize;

    T threadK = init_K;
    // sync till all threads init done
    __syncwarp();

    for (int i = tgId; i < N; i += kGroupSize) {
      int outer_id = i / inner_size;
      int inner_id = i % inner_size;
      auto &k = input[outer_id * bound * inner_size + bound_id * inner_size + inner_id];
      HybridAggregateOp<T>::aggregate(&threadK, k);
    }
    __syncwarp();

    _Pragma("unroll") for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      T k = __shfl_down_sync(0xffffffff, threadK, offset);
      HybridAggregateOp<T>::aggregate(&threadK, k);
    }
    __syncwarp();
    if (laneId == 0) {
      shared_K[warpId] = threadK;
    }
    __syncthreads();

    if (tgId < kWarpGroup / 2) {
      HybridAggregateOp<T>::aggregate((shared_K + (groupId * kWarpGroup) + tgId),
                                      (shared_K[(groupId * kWarpGroup) + tgId + 2]));
      __syncwarp();
      HybridAggregateOp<T>::aggregate((shared_K + (groupId * kWarpGroup) + tgId),
                                      (shared_K[(groupId * kWarpGroup) + tgId + 1]));
      __syncwarp();
    }

    // The first thread of each group write output
    if (tgId == 0) {
      output[bound_id] = shared_K[groupId * kWarpGroup];
    }
  }
}

template <typename T>
void CalBiasAddGrad(T *input, int bound, int outer_size, int inner_size, T *output, T init_K, cudaStream_t stream) {
  WarpGroupAggregate<T>
    <<<((bound + 3) / 4), kBlockSize, 0, stream>>>(outer_size, bound, inner_size, input, output, init_K);
  return;
}

template void CalBiasAddGrad<float>(float *input, int bound, int outer_size, int inner_size, float *output,
                                    float init_K, cudaStream_t cuda_stream);
template void CalBiasAddGrad<half>(half *input, int bound, int outer_size, int inner_size, half *output, half init_K,
                                   cudaStream_t cuda_stream);
