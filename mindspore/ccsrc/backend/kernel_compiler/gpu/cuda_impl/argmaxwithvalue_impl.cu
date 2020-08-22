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

#include "argmaxwithvalue_impl.cuh"
#include "runtime/device/gpu/cuda_common.h"
#include "include/cuda_fp16.h"
template <typename T, typename S>
__global__ void ArgmaxWithValue(const T *input, const int bound, int outerSize, int innerSize, S *index, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (outerSize); pos += blockDim.x * gridDim.x) {
    int inputOutterOffset = pos * innerSize * bound;
    int outputOutterOffset = pos * innerSize;
    for (int j = 0; j < innerSize; j++) {
      auto outputInnerOffset = outputOutterOffset + j;
      S idx = 0;
      T maxData = input[j + inputOutterOffset];
      for (S c = 0; c < bound; c++) {
        int offset = j + c * innerSize;
        auto inputData = input[inputOutterOffset + offset];
        idx = inputData > maxData ? c : idx;
        maxData = inputData > maxData ? inputData : maxData;
      }
      output[outputInnerOffset] = maxData;
      index[outputInnerOffset] = idx;
    }
  }
  return;
}

template <typename T, typename S>
__global__ void CASArgmaxWithValueStep1(const T *input, const int bound, int outerSize, int innerSize, S *index,
                                        T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (outerSize * innerSize * bound);
       pos += blockDim.x * gridDim.x) {
    int inputOutterOffset = pos / bound / innerSize * innerSize * bound;
    int outputOutterOffset = pos / bound / innerSize * innerSize;
    int j = pos % innerSize;
    int outputInnerOffset = outputOutterOffset + j;
    auto c = static_cast<S>(pos / innerSize % bound);

    int offset = j + c * innerSize;
    auto inputData = input[inputOutterOffset + offset];

    int assumed, oldIdx;
    do {
      oldIdx = index[outputInnerOffset];
      int offset = j + oldIdx * innerSize;
      auto oldData = input[inputOutterOffset + offset];
      if (inputData <= oldData) break;
      assumed = oldIdx;
      oldIdx = atomicCAS(index + outputInnerOffset, assumed, c);
    } while (assumed != oldIdx);
  }
  return;
}

template <typename T, typename S>
__global__ void CASArgmaxWithValueStep2(const T *input, const int bound, int outerSize, int innerSize, S *index,
                                        T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (outerSize * innerSize);
       pos += blockDim.x * gridDim.x) {
    int inputOutterOffset = pos / innerSize * innerSize * bound;
    int outputOutterOffset = pos / innerSize * innerSize;

    auto outputInnerOffset = outputOutterOffset + (pos % innerSize);
    auto c = index[outputInnerOffset];
    int offset = (pos % innerSize) + c * innerSize;
    output[outputInnerOffset] = input[inputOutterOffset + offset];
  }
  return;
}

template <typename T, typename S>
void CalArgmaxWithValue(const T *input, const int bound_, const int outerSize_, const int innerSize_, S *index,
                        T *output, cudaStream_t cuda_stream) {
  // ArgmaxWithValue<<<GET_BLOCKS(outerSize_), GET_THREADS, 0, cuda_stream>>>(input, bound_, outerSize_, innerSize_,
  //                                                                          index, output);
  CASArgmaxWithValueStep1<<<GET_BLOCKS(outerSize_ * innerSize_ * bound_), GET_THREADS, 0, cuda_stream>>>(
    input, bound_, outerSize_, innerSize_, index, output);
  CASArgmaxWithValueStep2<<<GET_BLOCKS(outerSize_ * innerSize_), GET_THREADS, 0, cuda_stream>>>(
    input, bound_, outerSize_, innerSize_, index, output);
  return;
}

template void CalArgmaxWithValue<float, int>(const float *input, const int bound_, const int outerSize_,
                                             const int innerSize_, int *index, float *output, cudaStream_t cuda_stream);
template void CalArgmaxWithValue<half, int>(const half *input, const int bound_, const int outerSize_,
                                            const int innerSize_, int *index, half *output, cudaStream_t cuda_stream);
