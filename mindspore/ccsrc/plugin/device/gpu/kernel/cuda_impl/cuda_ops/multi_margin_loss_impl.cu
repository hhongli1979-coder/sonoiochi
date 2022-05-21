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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/multi_margin_loss_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"
#include <iostream>
#include <stdio.h>

template <typename T>
__global__ void MultiMarginLossKernel(int64_t p, float margin, int64_t reduction, const T *input,  const int64_t *target, 
                                      const T *weight, T *output, int nframe,  int dim,  const uint32_t &device_id) {
  __shared__ T result;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nframe; pos += gridDim.x * blockDim.x) {
       const T *input_pos = input + pos*dim;
       T z = 0;
       int64_t target_pos = target[pos];//真实类别序号
      //  printf("%f\n", input[pos]);
       T input_target_pos = input_pos[target_pos];//真实类别概率
       for (int i = 0; i < dim; i += 1) {
         if (i == target_pos){
           continue;
         }
         T h = (T)margin - input_target_pos + input_pos[i];
         if (h < (T)0){
           continue;
         }
         h = (p==1) ? h : h*h;
         if (weight){
          //  printf("%f\n", weight[target_pos]);
           h *= (T)weight[target_pos];
         }
         z += h;
       }
      z /= (T)dim;
      if (reduction == 1){
        z /= (T)nframe;
      }
      output[pos] = z;
      // printf("%f %f %f\n", z,output[0],output[pos]);
  }  
  __syncthreads();
  if (threadIdx.x == 0 && reduction != 2){
    for (int i = 0; i<nframe*dim; i++){
      if (i==0){
        continue;
      }
      output[0] = output[0]+output[i]; 
    }  
  }                             
  }

//namespace str  
template <typename T>
void MultiMarginLoss(int64_t p, float margin, int64_t reduction, int nframe, int dim, const T *input,  const int64_t *target, 
                     const T *weight, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  // To used to scale output, maintains expected value during training
  MultiMarginLossKernel<<<CUDA_BLOCKS(device_id, nframe), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    p, margin, reduction, input, target, weight, output, nframe, dim, device_id);
}

template CUDA_LIB_EXPORT void MultiMarginLoss<float>(int64_t p, float margin, int64_t reduction, int nframe, int dim, const float *input, const int64_t *target, 
                                                      const float *weight, float *output, const uint32_t &device_id, 
                                                      cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void MultiMarginLoss<double>(int64_t p, float margin, int64_t reduction, int nframe, int dim, const double *input, const int64_t *target, 
                                                      const double *weight, double *output, const uint32_t &device_id, 
                                                      cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void MultiMarginLoss<half>(int64_t p, float margin, int64_t reduction, int nframe, int dim, const half *input, const int64_t *target, 
                                                      const half *weight, half *output, const uint32_t &device_id, 
                                                      cudaStream_t cuda_stream);
