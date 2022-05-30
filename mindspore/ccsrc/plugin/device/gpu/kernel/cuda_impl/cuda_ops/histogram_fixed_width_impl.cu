// /**
//  * Copyright 2022 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// #include <limits>
// #include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/histogram_fixed_width_impl.cuh"
// #include <cub/cub.cuh>  

// template <typename T>
// __global__ void HistogramFixedWidthKernel(int num_samples,const T* h_samples,const T* range,int32_t* h_histogram,
//                             const int32_t num_bins, cudaStream_t cuda_stream) {
//   int num_levels = num_bins + 1;
//   // T* h_levels = new T[num_levels];
//   // const double step = static_cast<double>(range[1]-range[0]) / static_cast<double>(num_bins);
//   // h_levels[0]=std::numeric_limits<T>::lowest();
//   // for (int i = 1; i < num_bins; i++) {h_levels[i] =static_cast<T>(static_cast<double>(range[0]) + step * i);}
//   // h_levels[num_bins] = std::numeric_limits<T>::max();
  
//   T *d_samples;
//   T* d_levels;
//   int32_t *d_histogram;
//   // cudaMalloc (&d_samples, num_samples * sizeof(T));
//   // cudaMemcpy (d_samples, h_samples, num_samples * sizeof(T), cudaMemcpyHostToDevice);
//   // cudaMalloc (&d_levels, num_levels* sizeof(T));
//   // cudaMemcpy (d_levels, h_levels, num_levels * sizeof(T), cudaMemcpyHostToDevice);
//   // cudaMalloc (&d_histogram, num_bins * sizeof(int32_t));
//   void *d_temp_storage = NULL;
//   size_t temp_storage_bytes = 0;

//   cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,d_samples, d_histogram, num_levels, d_levels, num_samples);
//   // cudaMalloc(&d_temp_storage, temp_storage_bytes);
//   // cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,d_samples, d_histogram, num_levels, d_levels, num_samples);  
//   // cudaMemcpy (h_histogram, d_histogram, (num_bins) * sizeof(int32_t), cudaMemcpyDeviceToHost);
//   printf("range[0] is %f ",static_cast<double>(range[0]));
//   return;
// }

// template <typename T>
// void CalHistogramFixedWidth(int inputx_num,const T* inputx,const T* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream) {
//   printf("start output");
//   printf("inputrange[0] is %f ",static_cast<double>(inputrange[0]));
//   HistogramFixedWidthKernel(inputx_num,inputx,inputrange,outputs,nbins,cuda_stream);
//   return;
// }

// template CUDA_LIB_EXPORT void CalHistogramFixedWidth<int32_t>(int inputx_num,const int32_t* inputx,const int32_t* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void CalHistogramFixedWidth<double>(int inputx_num,const double* inputx,const double* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void CalHistogramFixedWidth<float>(int inputx_num,const float* inputx,const float* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void CalHistogramFixedWidth<half>(int inputx_num,const half* inputx,const half* inputrange,int32_t* outputs,
//                             const int32_t nbins, cudaStream_t cuda_stream);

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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/histogram_fixed_width_impl.cuh"
#include <cub/cub.cuh>  
#include "include/cuda_fp16.h"

template <typename T>
__global__ void HistogramFixedWidthKernel(int num_samples,const T *d_samples,const T *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream) {

  void *d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,d_samples, d_histogram, num_levels, d_levels, num_samples,cuda_stream);
  cudaMalloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceHistogram::HistogramRange(d_temp_storage, temp_storage_bytes,d_samples, d_histogram, num_levels, d_levels, num_samples,cuda_stream);  

  return;
}

template <typename T>
void CalHistogramFixedWidth(int num_samples,const T *d_samples,const T *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream) {
  HistogramFixedWidthKernel<<<1,1>>>(num_samples,d_samples,d_levels,d_histogram,num_levels,cuda_stream);
  return;
}

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<int32_t>(int num_samples,const int32_t *d_samples,const int32_t *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<double>(int num_samples,const double *d_samples,const double *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<float>(int num_samples,const float *d_samples,const float *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalHistogramFixedWidth<half>(int num_samples,const half *d_samples,const half *d_levels,int32_t *d_histogram,int64_t num_levels,cudaStream_t cuda_stream);