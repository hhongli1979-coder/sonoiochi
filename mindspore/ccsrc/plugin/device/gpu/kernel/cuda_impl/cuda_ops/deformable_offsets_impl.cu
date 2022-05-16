/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/deformable_offsets_impl.cuh"
#include <stdio.h>
#include <stdint.h>
#include "include/cuda_fp16.h"

constexpr int OFFSET_NUM = 3;

template <typename T>
__device__ T DefromableBilinearNCHW(const T *input, const int width, const int height, const T x, const T y) {
  if (y <= static_cast<T>(-1) || y >= static_cast<T>(height) || x <= static_cast<T>(-1) || x >= static_cast<T>(width)) {
    return 0;
  }

  int left = floorf(x);
  int top = floorf(y);
  int right = left + 1;
  int bottom = top + 1;

  T l = x - static_cast<T>(left);
  T t = y - static_cast<T>(top);
  T r = static_cast<T>(1) - l;
  T b = static_cast<T>(1) - t;

  T lt = 0;
  T lb = 0;
  if (left >= 0) {
    if (top >= 0) {
      lt = input[top * width + left];
    }
    if (bottom <= height - 1) {
      lb = input[bottom * width + left];
    }
  }
  T rt = 0;
  T rb = 0;
  if (right <= width - 1) {
    if (top >= 0) {
      rt = input[top * width + right];
    }
    if (bottom <= height - 1) {
      rb = input[bottom * width + right];
    }
  }

  T w_lt = r * b;
  T w_rt = l * b;
  T w_lb = r * t;
  T w_rb = l * t;
  T val = (w_lt * lt + w_rt * rt + w_lb * lb + w_rb * rb);
  return val;
}

template <typename T>
__device__ T DefromableBilinearNHWC(const T *input, const int width, const int height, const int c, const T x,
                                    const T y) {
  if (y <= static_cast<T>(-1) || y >= static_cast<T>(height) || x <= static_cast<T>(-1) || x >= static_cast<T>(width)) {
    return 0;
  }

  int left = floorf(x);
  int top = floorf(y);
  int right = left + 1;
  int bottom = top + 1;

  T l = x - static_cast<T>(left);
  T t = y - static_cast<T>(top);
  T r = static_cast<T>(1) - l;
  T b = static_cast<T>(1) - t;

  T lt = 0;
  T lb = 0;
  if (left >= 0) {
    if (top >= 0) {
      lt = input[(top * width + left) * c];
    }
    if (bottom <= height - 1) {
      lb = input[(bottom * width + left) * c];
    }
  }
  T rt = 0;
  T rb = 0;
  if (right <= width - 1) {
    if (top >= 0) {
      rt = input[(top * width + right) * c];
    }
    if (bottom <= height - 1) {
      rb = input[(bottom * width + right) * c];
    }
  }

  T w_lt = r * b;
  T w_rt = l * b;
  T w_lb = r * t;
  T w_rb = l * t;
  T val = (w_lt * lt + w_rt * rt + w_lb * lb + w_rb * rb);
  return val;
}

__global__ void GenPositionGridKernel(const int kernel_h, const int kernel_w, const int stride_h, const int stride_w,
                                      const int dilations_h, const int dilations_w, const int pad_l, const int pad_t,
                                      const int output_w, const size_t num, int *position_grid) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    int y = i / output_w;
    int x = i % output_w;
    int pixel_y = y / kernel_h;
    int pixel_x = x / kernel_w;
    int kernel_y = y % kernel_h;
    int kernel_x = x % kernel_w;
    int index = i * 2;
    position_grid[index] = pixel_x * stride_w + kernel_x * dilations_w - pad_l;
    position_grid[index + 1] = pixel_y * stride_h + kernel_y * dilations_h - pad_t;
  }
}

template <class T>
__global__ void DeformableOffsetsNCHWKernel(const T *input, const T *offsets, const int *position_grid, const int c,
                                            const int output_n_dim, const int output_c_dim, const int output_w,
                                            const int c_size_per_dfm_group, const int offset_n_dim,
                                            const int offset_mask_dim, const int offset_group_dim,
                                            const int offset_kh_dim, const int offset_kw_dim, const int pixel_w,
                                            const int input_n_dim, const int input_c_dim, const int input_h,
                                            const int input_w, const int kernel_h, const int kernel_w, const size_t num,
                                            T *output) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    // Get original input position
    const int hw_idx = i % output_c_dim;
    const int position_grid_idx = hw_idx * 2;
    const int input_x = position_grid[position_grid_idx];
    const int input_y = position_grid[position_grid_idx + 1];
    // Get offsets
    const int n_index = i / output_n_dim;
    const int c_index = i / output_c_dim % c;
    const int x = hw_idx % output_w;
    const int y = hw_idx / output_w;
    const int dfm_group_index = c_index / c_size_per_dfm_group;
    const int pixel_x = x / kernel_w;
    const int pixel_y = y / kernel_h;
    const int kernel_x = x % kernel_w;
    const int kernel_y = y % kernel_h;
    const int y_offsets_offset = n_index * offset_n_dim // + 0 * offset_mask_dim
                                 + dfm_group_index * offset_group_dim + kernel_y * offset_kh_dim +
                                 kernel_x * offset_kw_dim + pixel_y * pixel_w + pixel_x;
    T y_offsets = offsets[y_offsets_offset];
    const int x_offsets_offset = y_offsets_offset + offset_mask_dim;
    T x_offsets = offsets[x_offsets_offset];
    const int mask_offset = x_offsets_offset + offset_mask_dim;
    T mask = offsets[mask_offset];
    // Deform
    T deformed_x = static_cast<T>(input_x) + x_offsets;
    T deformed_y = static_cast<T>(input_y) + y_offsets;
    const T *input_base = input + n_index * input_n_dim + c_index * input_c_dim;
    T bilinear_val = DefromableBilinearNCHW(input_base, input_w, input_h, deformed_x, deformed_y);
    output[i] = bilinear_val * mask;
  }
}

template <class T>
__global__ void DeformableOffsetsNHWCKernel(const T *input, const T *offsets, const int *position_grid, const int c,
                                            const int output_n_dim, const int output_hw_size, int output_w,
                                            const int c_size_per_dfm_group, const int offset_n_dim,
                                            const int offset_h_dim, const int offset_w_dim, const int offset_mask_dim,
                                            const int offset_group_dim, const int input_n_dim, const int input_h,
                                            const int input_w, const int kernel_h, const int kernel_w, const size_t num,
                                            T *output) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num; i += blockDim.x * gridDim.x) {
    // Get original input position
    const int hw_idx = (i / c) % output_hw_size;
    const int position_grid_idx = hw_idx * 2;
    const int input_x = position_grid[position_grid_idx];
    const int input_y = position_grid[position_grid_idx + 1];
    // Get offsets
    const int n_index = i / output_n_dim;
    const int x = hw_idx % output_w;
    const int y = hw_idx / output_w;
    const int c_index = i % c;
    const int dfm_group_index = c_index / c_size_per_dfm_group;
    const int pixel_x = x / kernel_w;
    const int pixel_y = y / kernel_h;
    const int kernel_x = x % kernel_w;
    const int kernel_y = y % kernel_h;
    const int y_offsets_offset = n_index * offset_n_dim + pixel_y * offset_h_dim +
                                 pixel_x * offset_w_dim
                                 // + 0 * offset_mask_dim
                                 + dfm_group_index * offset_group_dim + kernel_y * kernel_w + kernel_x;
    T y_offsets = offsets[y_offsets_offset];
    const int x_offsets_offset = y_offsets_offset + offset_mask_dim;
    T x_offsets = offsets[x_offsets_offset];
    const int mask_offset = x_offsets_offset + offset_mask_dim;
    T mask = offsets[mask_offset];
    // Deform
    T deformed_x = static_cast<T>(input_x) + x_offsets;
    T deformed_y = static_cast<T>(input_y) + y_offsets;
    const T *input_base = input + n_index * input_n_dim + c_index;
    T bilinear_val = DefromableBilinearNHWC(input_base, input_w, input_h, c, deformed_x, deformed_y);
    output[i] = bilinear_val * mask;
  }
}

template <class T>
void DeformableOffsetsNCHW(const T *input, const T *offsets, const int *position_grid, int n, int c, int input_h,
                           int input_w, int dfm_group, int kernel_h, int kernel_w, int output_h, int output_w,
                           T *output, const uint32_t device_id, cudaStream_t cuda_stream) {
  const int pixel_w = output_w / kernel_w;
  const int pixel_h = output_h / kernel_h;
  const int output_c_dim = output_h * output_w;
  const int output_n_dim = c * output_c_dim;
  const size_t num = n * output_n_dim;
  const int c_size_per_dfm_group = c / dfm_group;
  const int offset_kw_dim = pixel_h * pixel_w;
  const int offset_kh_dim = offset_kw_dim * kernel_w;
  const int offset_group_dim = offset_kh_dim * kernel_h;
  const int offset_mask_dim = offset_group_dim * dfm_group;
  const int offset_n_dim = offset_mask_dim * OFFSET_NUM;
  const int input_c_dim = input_h * input_w;
  const int input_n_dim = input_c_dim * c;
  DeformableOffsetsNCHWKernel<<<CUDA_BLOCKS(device_id, num), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    input, offsets, position_grid, c, output_n_dim, output_c_dim, output_w, c_size_per_dfm_group, offset_n_dim,
    offset_mask_dim, offset_group_dim, offset_kh_dim, offset_kw_dim, pixel_w, input_n_dim, input_c_dim, input_h,
    input_w, kernel_h, kernel_w, num, output);
}

template <class T>
void DeformableOffsetsNHWC(const T *input, const T *offsets, const int *position_grid, int n, int c, int input_h,
                           int input_w, int dfm_group, int kernel_h, int kernel_w, int output_h, int output_w,
                           T *output, const uint32_t device_id, cudaStream_t cuda_stream) {
  const int pixel_w = output_w / kernel_w;
  const int pixel_h = output_h / kernel_h;
  const int output_hw_size = output_w * output_h;
  const int output_n_dim = c * output_hw_size;
  const size_t num = n * output_n_dim;
  const int c_size_per_dfm_group = c / dfm_group;
  const int offset_group_dim = kernel_w * kernel_h;
  const int offset_mask_dim = offset_group_dim * dfm_group;
  const int offset_w_dim = offset_mask_dim * OFFSET_NUM;
  const int offset_h_dim = offset_w_dim * pixel_w;
  const int offset_n_dim = offset_h_dim * pixel_h;
  const int input_n_dim = input_h * input_w * c;
  DeformableOffsetsNHWCKernel<<<CUDA_BLOCKS(device_id, num), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    input, offsets, position_grid, c, output_n_dim, output_hw_size, output_w, c_size_per_dfm_group, offset_n_dim,
    offset_h_dim, offset_w_dim, offset_mask_dim, offset_group_dim, input_n_dim, input_h, input_w, kernel_h, kernel_w,
    num, output);
}

void GenPositionGrid(const int kernel_h, const int kernel_w, const int stride_h, const int stride_w,
                     const int dilations_h, const int dilations_w, const int pad_l, const int pad_t, const int output_w,
                     const size_t num, int *position_grid, const uint32_t device_id, cudaStream_t cuda_stream) {
  GenPositionGridKernel<<<CUDA_BLOCKS(device_id, num), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    kernel_h, kernel_w, stride_h, stride_w, dilations_h, dilations_w, pad_l, pad_t, output_w, num, position_grid);
}

template CUDA_LIB_EXPORT void DeformableOffsetsNCHW<float>(const float *input, const float *offsets,
                                                           const int *position_grid, int n, int c, int input_h,
                                                           int input_w, int dfm_group, int kernel_h, int kernel_w,
                                                           int output_h, int output_w, float *output,
                                                           const uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void DeformableOffsetsNCHW<half>(const half *input, const half *offsets,
                                                          const int *position_grid, int n, int c, int input_h,
                                                          int input_w, int dfm_group, int kernel_h, int kernel_w,
                                                          int output_h, int output_w, half *output,
                                                          const uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void DeformableOffsetsNHWC<float>(const float *input, const float *offsets,
                                                           const int *position_grid, int n, int c, int input_h,
                                                           int input_w, int dfm_group, int kernel_h, int kernel_w,
                                                           int output_h, int output_w, float *output,
                                                           const uint32_t device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void DeformableOffsetsNHWC<half>(const half *input, const half *offsets,
                                                          const int *position_grid, int n, int c, int input_h,
                                                          int input_w, int dfm_group, int kernel_h, int kernel_w,
                                                          int output_h, int output_w, half *output,
                                                          const uint32_t device_id, cudaStream_t cuda_stream);