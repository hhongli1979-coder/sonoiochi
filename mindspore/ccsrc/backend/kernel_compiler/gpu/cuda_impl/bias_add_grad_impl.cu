/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "backend/kernel_compiler/gpu/cuda_impl/util.cuh"
#include "runtime/device/gpu/cuda_common.h"
#include "backend/kernel_compiler/gpu/cuda_impl/bias_add_grad_impl.cuh"
#include <iostream>

const int kWarpSize = 32;

template <typename T>
__global__ void BiasAddGradNHWC(const size_t size, const int bias_size, 
                                const T*  dy, T*  db) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += blockDim.x * gridDim.x) {
    int bias_offset = pos % bias_size;
    MsAtomicAdd(db + bias_offset, dy[pos]);
    if(__hisnan(dy[pos])||(__hisinf(dy[pos]) != 0)){
      printf("dy %f \n", float(dy[pos]));
    }
    if(__hisnan(db[bias_offset])||(__hisinf(db[bias_offset]) != 0)){
      printf("db %f %f\n",float(db[bias_offset]), float(dy[pos]));
    }
  }
  return;
}

template <typename T>
__global__ void BiasAddGradNHWC_shared(const size_t size, const size_t bias_size, 
                                const T*  dy, T*  db) {
  extern __shared__ __align__(8) char s_buf[];
  float* s_data = reinterpret_cast<float*>(s_buf);
  for (int index = threadIdx.x; index < bias_size; index += blockDim.x) {
    s_data[index] = float(0);
  }
  __syncthreads();

  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < size;
       index += blockDim.x * gridDim.x) {
    int bias_offset = index % bias_size;
    MsAtomicAdd(s_data + bias_offset, float(dy[index]));
  }
  __syncthreads();

  for (int index = threadIdx.x; index < bias_size; index += blockDim.x) {
    MsAtomicAdd(db + index, T(s_data[index]));
  }
  return;
}

template <typename T>
__global__ void BiasAddGradNCHW(const size_t size, const int bias_size, const int height,  const int width,
                                const T*  dy, T*  db) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += blockDim.x * gridDim.x) {
    int pos2 = pos / (width * height);
    int bias_offset = pos2 % bias_size;
    MsAtomicAdd(db + bias_offset, dy[pos]);
  }
  return;
}

template <typename T>
__global__ void BiasAddGradNCHW_shared(const size_t size, const int batch, const int bias_size, const int height,  const int width, const int group_size,
                                       const T*  dy, T*  db) {
  const int kSDataSize = 32;
  __shared__ float s_data[kSDataSize];
  for (int index = threadIdx.x; index < kSDataSize; index += blockDim.x) {
    s_data[index] = float(0);
  }
  __syncthreads();

  int image_size = height * width;
  int bias_index = blockIdx.x % bias_size;
  int group_index = blockIdx.x / bias_size;
  int total_count = batch * image_size;
  float sum(0);

  for (int index = group_index * blockDim.x + threadIdx.x;
       index < total_count; index += blockDim.x * group_size) {
    int image_offset = index % image_size;
    int batch = index / image_size;
    T val = *(dy + (batch * bias_size + bias_index) * image_size + image_offset);
    sum += float(val);
  }

  int bias_offset = threadIdx.x % 32;
  MsAtomicAdd(s_data + bias_offset, sum);
  __syncthreads();

  int thread_index = threadIdx.x;
  if (thread_index < 32) {
    float data = s_data[thread_index];
    for (int delta = kWarpSize / 2; delta > 0; delta /= 2) {
      __shfl_xor_sync(0xffffffff, data, delta);
    }
    if (thread_index == 0) {
      MsAtomicAdd(db + bias_index, T(data));
    }
  }
  return;
}

template <typename T>
__global__ void FillDb(T *db, const size_t bias_size) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < bias_size; pos += blockDim.x * gridDim.x) {
    db[pos] = T(0.0);
  }
  return;
}


template <typename T>
void CalBiasAddGradNCHW(const size_t size, const size_t bias_size, const int height, const int width,
                        const T*  dy, T*  db,  cudaStream_t cuda_stream) {
  std::cout << "NCHW SHARED. .." << std::endl;
  int batch_size = size / bias_size / height / width;
  std::cout << "batch_size. .." << batch_size << std::endl;
  int block_num = GET_BLOCKS(size);
  int thread_num = GET_THREADS;
  int group_size = (block_num + bias_size - 1) / bias_size;
  block_num = group_size * bias_size;
  if (thread_num < kWarpSize) {
    thread_num = kWarpSize;
  }
  FillDb<<<GET_BLOCKS(bias_size), GET_THREADS, 0, cuda_stream>>>(db, bias_size);
  BiasAddGradNCHW_shared<<<block_num, thread_num, 0, cuda_stream>>>(size, batch_size, bias_size, height, width, group_size, dy, db);
  // BiasAddGradNCHW<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, bias_size, height, width, dy, db);
  return;
}
template <typename T>
void CalBiasAddGradNHWC(const size_t size, const size_t bias_size,
                        const T*  dy, T*  db,  cudaStream_t cuda_stream) {
  std::cout << "NHWC. .." << std::endl;
  FillDb<<<GET_BLOCKS(bias_size), GET_THREADS, 0, cuda_stream>>>(db, bias_size);
  // BiasAddGradNHWC<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, bias_size, dy, db);
  size_t shared_memory_size = bias_size * sizeof(float);
  BiasAddGradNHWC_shared<<<GET_BLOCKS(size), GET_THREADS, shared_memory_size, cuda_stream>>>(size, bias_size, dy, db);
  return;
}

template void CalBiasAddGradNCHW(const size_t size, const size_t bias_size, const int height, const int width,
                                 const float*  dy, float*  db, cudaStream_t cuda_stream);
template void CalBiasAddGradNCHW(const size_t size, const size_t bias_size, const int height, const int width,
                                 const half*  dy, half*  db, cudaStream_t cuda_stream);
template void CalBiasAddGradNHWC(const size_t size, const size_t bias_size,
                                 const float*  dy, float*  db,  cudaStream_t cuda_stream);
template void CalBiasAddGradNHWC(const size_t size, const size_t bias_size,
                                 const half*  dy, half*  db,  cudaStream_t cuda_stream);