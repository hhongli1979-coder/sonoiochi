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


#include "backend/kernel_compiler/gpu/cuda_impl/util.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/batchnorm_grad_impl.cuh"

__global__ void BatchNormGradInit(const int channel, float *bn_bias, float *value_buff) {
  for (size_t pos = threadIdx.x + blockIdx.x * blockDim.x; pos < channel; pos += gridDim.x * blockDim.x) {
    bn_bias[pos] = 0.0f;
    value_buff[pos] = 0.0f;
  }
}

template <typename T>
__global__ void BatchNormGradChannelSum(const int size, const int channel, const int height, const int width,
                                        const T *dy, const T *input_x, const float *saved_mean, float *value_buff) {
  float tmp;
  int channel_idx;
  for (size_t pos = threadIdx.x + blockIdx.x * blockDim.x; pos < size; pos += gridDim.x * blockDim.x) {
    // part 2
    channel_idx = pos / (height * width) % channel;
    tmp = static_cast<float>(dy[pos]) * (static_cast<float>(input_x[pos]) - saved_mean[channel_idx]);
    MsAtomicAdd(&(value_buff[channel_idx]), tmp);
  }
}

template <typename T>
__global__ void BatchNormGradFreeze(const int size, const int channel, const int height, const int width, const T *dy,
                                    const T *input_x, const float *scale, const float *saved_mean,
                                    const float *saved_variance, const float epsilon, float *value_buff, T *dx,
                                    float *bn_scale, float *bn_bias) {
  int channel_idx;
  float rsqrt_val;
  for (size_t pos = threadIdx.x + blockIdx.x * blockDim.x; pos < size; pos += gridDim.x * blockDim.x) {
    // bn_bias  = sum(dy)
    // bn_scale = sum(dy * (input_x - saved_mean)) * rsqrt(saved_variance + epsilon)
    // dx = dy * (scale * rsqrt(saved_variance + epsilon))

    // for example 4-D: pos = pos_array[0] * output_shape[1] * output_shape[2] * output_shape[3] +
    //                        pos_array[1] * output_shape[2] * output_shape[3] +
    //                        pos_array[2] * output_shape[3] +
    //                        pos_array[3]
    // pos_array[0] = pos / (d2 * d3 * d4) % d1;
    // pos_array[1] = pos / (d3 * d4) % d2;
    // pos_array[2] = pos / (d4) % d3;
    // pos_array[3] = pos % d4;
    channel_idx = pos / (height * width) % channel;  // channel
    // normalization on channels
    MsAtomicAdd(&(bn_bias[channel_idx]), static_cast<float>(dy[pos]));
    // part 1
    rsqrt_val = __frsqrt_rn(saved_variance[channel_idx] + epsilon);
    dx[pos] = dy[pos] * static_cast<T>(scale[channel_idx] * rsqrt_val);
    if (pos < channel) {
      bn_scale[pos] = rsqrt_val * value_buff[channel_idx];
    }
  }
}

template <typename T>
void BatchNormFreezeGrad(const int size, const int channel, const int height, const int width, const T *dy,
                         const T *input_x, const float *scale, const float *saved_mean, const float *saved_variance,
                         const float epsilon, float *value_buff, T *dx, float *bn_scale, float *bn_bias,
                         cudaStream_t cuda_stream) {
  BatchNormGradInit<<<GET_BLOCKS(channel), GET_THREADS, 0, cuda_stream>>>(channel, bn_bias, value_buff);
  BatchNormGradChannelSum<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, channel, height, width, dy, input_x,
                                                                             saved_mean, value_buff);
  BatchNormGradFreeze<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, channel, height, width, dy, input_x,
                                                                         scale, saved_mean, saved_variance, epsilon,
                                                                         value_buff, dx, bn_scale, bn_bias);
  return;
}

template void BatchNormFreezeGrad<float>(const int size, const int channel, const int height, const int width,
                                         const float *dy, const float *input_x, const float *scale,
                                         const float *saved_mean, const float *saved_variance, const float epsilon,
                                         float *value_buff, float *dx, float *bn_scale, float *bn_bias,
                                         cudaStream_t cuda_stream);
template void BatchNormFreezeGrad<half>(const int size, const int channel, const int height, const int width,
                                        const half *dy, const half *input_x, const float *scale, const float *saved_mean,
                                        const float *saved_variance, const float epsilon, float *value_buff, half *dx,
                                        float *bn_scale, float *bn_bias, cudaStream_t cuda_stream);
