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

#include <limits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/histogram_fixed_width_impl.cuh"
#include "include/cuda_fp16.h"
#include <cub/device/device_histogram.cuh>


template <typename T>
__device__ void HistogramFixedWidthKernel(int inputx_num,const T* inputx,const T* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream) {
  void* d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  int num_levels=nbins+1;
  T* d_levels = new T[num_levels];
  const double step = static_cast<double>(inputrange[1]-inputrange[0]) / static_cast<double>(nbins);
  d_levels[0]=std::numeric_limits<T>::lowest();
  for (int i = 1; i < nbins; i++) {d_levels[i] =static_cast<T>(static_cast<double>(inputrange[0]) + step * i);}
  d_levels[nbins] = std::numeric_limits<T>::max();
  cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
  cudaMalloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
}

// template <>
// __global__ void HistogramFixedWidthKernel(int inputx_num,const int32_t* inputx,const int32_t* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream) {
//   void* d_temp_storage = NULL;
//   size_t temp_storage_bytes = 0;
//   int num_levels=nbins+1;
//   int* d_levels = new int[num_levels];
//   const double step = static_cast<double>(inputrange[1]-inputrange[0]) / static_cast<double>(nbins);
//   d_levels[0]=std::numeric_limits<int32_t>::lowest();
//   for (int i = 1; i < nbins; i++) {d_levels[i] =static_cast<int32_t>(static_cast<double>(inputrange[0]) + step * i);}
//   d_levels[nbins] = std::numeric_limits<int32_t>::max();
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
//   cudaMalloc(&d_temp_storage, temp_storage_bytes);
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
// }

// template <>
// __global__ void HistogramFixedWidthKernel(int inputx_num,const double* inputx,const double* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream) {
//   void* d_temp_storage = NULL;
//   size_t temp_storage_bytes = 0;
//   int num_levels=nbins+1;
//   double* d_levels = new double[num_levels];
//   const double step = static_cast<double>(inputrange[1]-inputrange[0]) / static_cast<double>(nbins);
//   d_levels[0]=std::numeric_limits<double>::lowest();
//   for (int i = 1; i < nbins; i++) {d_levels[i] =static_cast<double>(static_cast<double>(inputrange[0]) + step * i);}
//   d_levels[nbins] = std::numeric_limits<double>::max();
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
//   cudaMalloc(&d_temp_storage, temp_storage_bytes);
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
// }

// template <>
// __global__ void HistogramFixedWidthKernel(int inputx_num,const float* inputx,const float* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream) {
//   void* d_temp_storage = NULL;
//   size_t temp_storage_bytes = 0;
//   int num_levels=nbins+1;
//   float* d_levels = new float[num_levels];
//   const double step = static_cast<double>(inputrange[1]-inputrange[0]) / static_cast<double>(nbins);
//   d_levels[0]=std::numeric_limits<float>::lowest();
//   for (int i = 1; i < nbins; i++) {d_levels[i] =static_cast<float>(static_cast<double>(inputrange[0]) + step * i);}
//   d_levels[nbins] = std::numeric_limits<float>::max();
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
//   cudaMalloc(&d_temp_storage, temp_storage_bytes);
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
// }

// template <>
// __global__ void HistogramFixedWidthKernel(int inputx_num,const half* inputx,const half* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream) {
//   void* d_temp_storage = NULL;
//   size_t temp_storage_bytes = 0;
//   int num_levels=nbins+1;
//   half* d_levels = new half[num_levels];
//   const double step = static_cast<double>(inputrange[1]-inputrange[0]) / static_cast<double>(nbins);
//   d_levels[0]=std::numeric_limits<half>::lowest();
//   for (int i = 1; i < nbins; i++) {d_levels[i] =static_cast<half>(static_cast<double>(inputrange[0]) + step * i);}
//   d_levels[nbins] = std::numeric_limits<half>::max();
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
//   cudaMalloc(&d_temp_storage, temp_storage_bytes);
//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,inputx, outputs, num_levels, d_levels, inputx_num,cuda_stream);
// }







template <typename T>
void CalHistogramFixedWidth(int inputx_num,const T* inputx,const T* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream) {
  HistogramFixedWidthKernel<<<1,1,0,cuda_stream>>>(inputx_num,inputx,inputrange,outputs,nbins,cuda_stream);
  return;
}

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<int32_t>(int inputx_num,const int32_t* inputx,const int32_t* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<double>(int inputx_num,const double* inputx,const double* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<float>(int inputx_num,const float* inputx,const float* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<half>(int inputx_num,const half* inputx,const half* inputrange,int32_t* outputs,
                            const int32_t nbins, cudaStream_t cuda_stream);