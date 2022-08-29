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

#include "reduce_std_impl.cuh"
template <typename T>
__global__ void ReduceStdKernel(int size,  T *x, T *y1, T *y2) {
 int myID = blockIdx.x * blockDim.x + threadIdx.x;
 int tid = threadIdx.x;
 x[tid] = (x[myID] - y2[blockIdx.x]) * (x[myID] - y2[blockIdx.x]);
 __syncthreads();

 for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
   if (tid < s) {
     x[tid] += x[tid + s];
   }
   __syncthreads();
 }
 if (tid == 0) {
   y1[blockIdx.x] = sqrt(static_cast<float>(x[myID])) / sqrt(static_cast<float>(blockDim.x));
 }
 return;

}

template <typename T>
void CalReduceStd(int size,  T *x, T *y1, T *y2, const uint32_t &device_id, cudaStream_t cuda_stream) {
 ReduceStdKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, x, y1, y2);
 return;
}

template CUDA_LIB_EXPORT void CalReduceStd<half>(int size,  half *x, half *y1, half *y2, const uint32_t &device_id,
                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStd<float>(int size, float  *x, float *y1, float *y2,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStd<double>(int size,  double *x, double *y1, double *y2,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);