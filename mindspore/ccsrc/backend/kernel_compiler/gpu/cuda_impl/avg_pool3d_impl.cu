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

#include "backend/kernel_compiler/gpu/cuda_impl/avg_pool3d_impl.cuh"

/*
  size_t in_d, size_t in_h, size_t in_w, size_t out_d, size_t out_h, size_t out_w, size_t kerD,
  size_t kerH, size_t kerW, size_t strD, size_t strH, size_t strW, size_t padD, size_t padH, size_t padW,
*/
template <typename T>
__global__ void ApplyAvgPool3DKernel(const size_t size, size_t channel, T *input_data, T *output_data,
  AVG_POOL3D_PARA pool_para, bool count_include_pad, int64_t divisor_override) {
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < size; tid += gridDim.x * blockDim.x) {
    size_t divisor = divisor_override;
    size_t n_idx, c_idx, d_idx, h_idx, w_idx;

    size_t in_d = pool_para.in_size_d;
    size_t in_h = pool_para.in_size_h;
    size_t in_w = pool_para.in_size_w;
    size_t out_d = pool_para.out_size_d;
    size_t out_h = pool_para.out_size_h;
    size_t out_w = pool_para.out_size_w;
    size_t kerD = pool_para.kernel_size_d;
    size_t kerH = pool_para.kernel_size_h;
    size_t kerW = pool_para.kernel_size_w;
    size_t strD = pool_para.stride_size_d;
    size_t strH = pool_para.stride_size_h;
    size_t strW = pool_para.stride_size_w;
    size_t padDL = pool_para.padding_d_l;
    size_t padHL = pool_para.padding_h_l;
    size_t padWL = pool_para.padding_w_l;
    size_t padDR = pool_para.padding_d_r;
    size_t padHR = pool_para.padding_h_r;
    size_t padWR = pool_para.padding_w_r;

    w_idx = tid % out_w;
    h_idx = (tid / out_w) % out_h;
    d_idx = (tid / out_w / out_h) % out_d;
    c_idx = (tid / out_w / out_h / out_d) % channel;
    n_idx = tid / out_w / out_h / out_d / channel;

    T *ip = input_data + (n_idx * channel + c_idx) * in_d * in_h * in_w;
    
    int d_start = d_idx * strD - padDL;
    int h_start = h_idx * strH - padHL;
    int w_start = w_idx * strW - padWL;
    size_t d_end = min(d_start + kerD, in_d + padDR);
    size_t h_end = min(h_start + kerH, in_h + padHR);
    size_t w_end = min(w_start + kerW, in_w + padWR);

    size_t d_start2 = max(d_start, 0);
    size_t h_start2 = max(h_start, 0);
    size_t w_start2 = max(w_start, 0);
    size_t d_end2 = min(d_end, in_d);
    size_t h_end2 = min(h_end, in_h);
    size_t w_end2 = min(w_end, in_w);

    if (divisor_override == 0) {
      if (count_include_pad) {
        divisor = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
      } else {
        divisor = (d_end2 - d_start2) * (h_end2 - h_start2) * (w_end2 - w_start2);
      }
    }

    T sum = static_cast<T>(0.0);
    for (auto d = d_start2; d < d_end2; ++d) {
      for (auto h = h_start2; h < h_end2; ++h) {
        for (auto w = w_start2; w < w_end2; ++w) {
          sum += ip[(d * in_h + h) * in_w + w];
        }
      }
    }
    output_data[tid] = sum / divisor;
  }
}

template <>
__global__ void ApplyAvgPool3DKernel(const size_t size, size_t channel, float *input_data, float *output_data,
  AVG_POOL3D_PARA pool_para, bool count_include_pad, int64_t divisor_override) {
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < size; tid += gridDim.x * blockDim.x) {
    size_t divisor = divisor_override;
    size_t n_idx, c_idx, d_idx, h_idx, w_idx;

    size_t in_d = pool_para.in_size_d;
    size_t in_h = pool_para.in_size_h;
    size_t in_w = pool_para.in_size_w;
    size_t out_d = pool_para.out_size_d;
    size_t out_h = pool_para.out_size_h;
    size_t out_w = pool_para.out_size_w;
    size_t kerD = pool_para.kernel_size_d;
    size_t kerH = pool_para.kernel_size_h;
    size_t kerW = pool_para.kernel_size_w;
    size_t strD = pool_para.stride_size_d;
    size_t strH = pool_para.stride_size_h;
    size_t strW = pool_para.stride_size_w;
    size_t padDL = pool_para.padding_d_l;
    size_t padHL = pool_para.padding_h_l;
    size_t padWL = pool_para.padding_w_l;
    size_t padDR = pool_para.padding_d_r;
    size_t padHR = pool_para.padding_h_r;
    size_t padWR = pool_para.padding_w_r;

    w_idx = tid % out_w;
    h_idx = (tid / out_w) % out_h;
    d_idx = (tid / out_w / out_h) % out_d;
    c_idx = (tid / out_w / out_h / out_d) % channel;
    n_idx = tid / out_w / out_h / out_d / channel;

    float *ip = input_data + (n_idx * channel + c_idx) * in_d * in_h * in_w;
    
    int d_start = d_idx * strD - padDL;
    int h_start = h_idx * strH - padHL;
    int w_start = w_idx * strW - padWL;
    size_t d_end = min(d_start + kerD, in_d + padDR);
    size_t h_end = min(h_start + kerH, in_h + padHR);
    size_t w_end = min(w_start + kerW, in_w + padWR);

    size_t d_start2 = max(d_start, 0);
    size_t h_start2 = max(h_start, 0);
    size_t w_start2 = max(w_start, 0);
    size_t d_end2 = min(d_end, in_d);
    size_t h_end2 = min(h_end, in_h);
    size_t w_end2 = min(w_end, in_w);

    if (divisor_override == 0) {
      if (count_include_pad) {
        divisor = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
      } else {
        divisor = (d_end2 - d_start2) * (h_end2 - h_start2) * (w_end2 - w_start2);
      }
    }

    float sum = 0.0;
    for (auto d = d_start2; d < d_end2; ++d) {
      for (auto h = h_start2; h < h_end2; ++h) {
        for (auto w = w_start2; w < w_end2; ++w) {
          sum += ip[(d * in_h + h) * in_w + w];
        }
      }
    }
    output_data[tid] = sum / __uint2float_rn(divisor);
  }
}

template <>
__global__ void ApplyAvgPool3DKernel(const size_t size, size_t channel, half *input_data, half *output_data,
  AVG_POOL3D_PARA pool_para, bool count_include_pad, int64_t divisor_override) {
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < size; tid += gridDim.x * blockDim.x) {
    size_t divisor = divisor_override;
    size_t n_idx, c_idx, d_idx, h_idx, w_idx;

    size_t in_d = pool_para.in_size_d;
    size_t in_h = pool_para.in_size_h;
    size_t in_w = pool_para.in_size_w;
    size_t out_d = pool_para.out_size_d;
    size_t out_h = pool_para.out_size_h;
    size_t out_w = pool_para.out_size_w;
    size_t kerD = pool_para.kernel_size_d;
    size_t kerH = pool_para.kernel_size_h;
    size_t kerW = pool_para.kernel_size_w;
    size_t strD = pool_para.stride_size_d;
    size_t strH = pool_para.stride_size_h;
    size_t strW = pool_para.stride_size_w;
    size_t padDL = pool_para.padding_d_l;
    size_t padHL = pool_para.padding_h_l;
    size_t padWL = pool_para.padding_w_l;
    size_t padDR = pool_para.padding_d_r;
    size_t padHR = pool_para.padding_h_r;
    size_t padWR = pool_para.padding_w_r;

    w_idx = tid % out_w;
    h_idx = (tid / out_w) % out_h;
    d_idx = (tid / out_w / out_h) % out_d;
    c_idx = (tid / out_w / out_h / out_d) % channel;
    n_idx = tid / out_w / out_h / out_d / channel;

    half *ip = input_data + (n_idx * channel + c_idx) * in_d * in_h * in_w;
    
    int d_start = d_idx * strD - padDL;
    int h_start = h_idx * strH - padHL;
    int w_start = w_idx * strW - padWL;
    size_t d_end = min(d_start + kerD, in_d + padDR);
    size_t h_end = min(h_start + kerH, in_h + padHR);
    size_t w_end = min(w_start + kerW, in_w + padWR);

    size_t d_start2 = max(d_start, 0);
    size_t h_start2 = max(h_start, 0);
    size_t w_start2 = max(w_start, 0);
    size_t d_end2 = min(d_end, in_d);
    size_t h_end2 = min(h_end, in_h);
    size_t w_end2 = min(w_end, in_w);

    if (divisor_override == 0) {
      if (count_include_pad) {
        divisor = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
      } else {
        divisor = (d_end2 - d_start2) * (h_end2 - h_start2) * (w_end2 - w_start2);
      }
    }

    half sum = 0.0;
    for (auto d = d_start2; d < d_end2; ++d) {
      for (auto h = h_start2; h < h_end2; ++h) {
        for (auto w = w_start2; w < w_end2; ++w) {
          sum += ip[(d * in_h + h) * in_w + w];
        }
      }
    }
    output_data[tid] = sum / __uint2half_rn(divisor);
  }
}

template <typename T>
void ApplyAvgPool3D(const size_t size, size_t channel, T *input_data, T *output_data, AVG_POOL3D_PARA pool_para,
  bool count_include_pad_, int64_t divisor_override, cudaStream_t cuda_stream) {
  ApplyAvgPool3DKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(
    size, channel, input_data, output_data, pool_para, count_include_pad_, divisor_override);
}

template void ApplyAvgPool3D<float>(const size_t size, size_t channel, float *input_data, float *output_data,
  AVG_POOL3D_PARA pool_para, bool count_include_pad_, int64_t divisor_override, cudaStream_t cuda_stream);

template void ApplyAvgPool3D<half>(const size_t size, size_t channel, half *input_data, half *output_data,
  AVG_POOL3D_PARA pool_para, bool count_include_pad_, int64_t divisor_override, cudaStream_t cuda_stream);