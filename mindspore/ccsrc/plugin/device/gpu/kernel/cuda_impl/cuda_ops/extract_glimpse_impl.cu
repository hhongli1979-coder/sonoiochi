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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/extract_glimpse_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include "include/cuda_runtime.h"
/*
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/hal/device/gpu_device_address.h"
*/
#include "include/cuda_fp16.h"

#include <string>
#include <random>
#include <iostream>
#include <algorithm>
#include <utility>
#include <functional>
#include <cmath>
#include <tuple>
#include <type_traits>
#include "curand_kernel.h"
/*
using std::random_device;
const size_t kNumber10 = 10;
const float kNumber11 = 0.5;
std::random_device rd;
std::mt19937 gen(rd());
std::uniform_real_distribution<float> dis_uniform(-1, 1);
std::normal_distribution<float> dis_normal(kNumber10, kNumber11);
*/
template <typename T>
__global__ void CalExtractGlimpseKernel(const size_t v, const size_t batch_cnt, const size_t channels,
                                        const size_t image_height, const size_t image_width,
                                        ExtractGlimpsenoiseMode noise,
                                        const bool centered, const bool normalized, const bool uniform_noise,
                                        const T *inputs, const int *size, const T *offsets,
                                        T *output) {
/*  
  using std::random_device;
  const size_t kNumber10 = 10;
  const float kNumber11 = 0.5;
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis_uniform(-1, 1);
  std::normal_distribution<float> dis_normal(kNumber10, kNumber11);
*/
  curandState localState;
  uint64_t g_height = size[0], g_width = size[1];
  uint64_t size1 = image_width * image_height * channels;
  uint64_t size2 = image_width * channels;
  uint64_t size3 = g_height * g_width * channels;
  uint64_t size4 = size3 / g_height;
  uint64_t g_size = g_width * g_height;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < v; pos += blockDim.x * gridDim.x) {
    uint64_t i = pos / (g_size * channels);
    float x = offsets[i << 1];
    float y = offsets[(i << 1) + 1];
    if (normalized) {
      x *= image_height;
      y *= image_width;
      if (centered) {
        x /= 2.0;
        y /= 2.0;
        x += image_height / 2.0;
        y += image_width / 2.0;
        x -= g_height / 2.0;
        y -= g_width / 2.0;
      }
    }
    if (centered) {
      x += image_height / 2.0;
      y += image_width / 2.0;
    }
    int64_t v = (pos - i * g_size * channels) / channels;
    int64_t j = v / g_width, k = v % g_width;
    uint64_t a = x + j, b = y + k;
    uint64_t u = pos % channels;
    if (a >= image_height or b >= image_width) {
      if (uniform_noise) {
        //output[pos] = dis_uniform(gen);
        //output[pos] = 2;
        output[pos] = curand_uniform(&localState);
      }
      else if (noise == ExtractGlimpsenoiseMode::ZERO) {
        output[pos] = 0.0f;
        //output[pos] = 0;
      }
      else if (noise == ExtractGlimpsenoiseMode::GAUSSIAN) {
        //output[pos] = std::max(0.0f, dis_normal(gen));
        //output[pos] = 1;
        output[pos] = curand_normal(&localState);
      }
      else if (noise == ExtractGlimpsenoiseMode::UNIFORM) {
        //output[pos] = dis_uniform(gen);
        //output[pos] = 2;
        output[pos] = curand_uniform(&localState);
      }
      //else {
      //  MS_LOG(EXCEPTION) << "noise type unsupported.";
      //}
    }
    else {
      uint64_t w = i * size1 + a * size2 + b * channels;
      output[pos] = inputs[w + u];
    }
  }
}

template <typename T>
void CalExtractGlimpse(const size_t v, const size_t batch_cnt, const size_t channels,
                       const size_t image_height, const size_t image_width,
                       const ExtractGlimpsenoiseMode noise,
                       const bool centered, const bool normalized, const bool uniform_noise,
                       const T *inputs, const int *size, const T *offsets, T *output,
                       cudaStream_t cuda_stream) {
  CalExtractGlimpseKernel<<<GET_BLOCKS(v),GET_THREADS, 0, cuda_stream>>>(v, batch_cnt, channels, image_height,
                                                                         image_width, noise, centered, normalized,
                                                                         uniform_noise, inputs, size, offsets, output);
  return;
}

template CUDA_LIB_EXPORT void CalExtractGlimpse<float>(const size_t v, const size_t batch_cnt, const size_t channels,
                                                       const size_t image_height, const size_t image_width,
                                                       const ExtractGlimpsenoiseMode noise, const bool centered,
                                                       const bool normalized, const bool uniform_noise,
                                                       const float *inputs, const int *size, const float *offsets,
                                                       float *output, cudaStream_t cuda_stream);

