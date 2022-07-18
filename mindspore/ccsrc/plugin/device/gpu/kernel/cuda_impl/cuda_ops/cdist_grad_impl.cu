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
 * limitations under the License
 */

#include "cdist_grad_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include <stdlib.h>

template <typename T>
__device__ __forceinline__ T sign(T val) {
  return ((0.0) < static_cast<float>(val)) - (static_cast<float>(val) < (0.0));
}

template <typename T>
__global__ void InitOutput(T *x_grad, const size_t x_size) {
  T zero = 0.0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < x_size; pos += blockDim.x * gridDim.x) {
    x_grad[pos] = zero;
  }
  return;
}

//ONE
template <typename T>
__global__ void CdistGradOne(T *grad, T *dist, T *t1, T *t2, T *res, double p, int64_t r1, int64_t r2, int64_t m,
                             int64_t count, size_t r_size, int64_t l1_size, int64_t l2_size) {
  const int y = (blockIdx.y * gridDim.z + blockIdx.z) * blockDim.y + threadIdx.y;
  const int init = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= count || init >= m) {
    return;
  }
  const int l = y / r_size;
  const int k = y % r_size;
  const int stride = blockDim.x * gridDim.x;
  const int l_size = r_size * m;

  int64_t i = k / r2;
  int64_t j = k % r2;

  // const float grad_k = static_cast<float>(grad[k]);
  // const float dist_k = static_cast<float>(dist[k]);
  const T grad_k = grad[k];
  const T dist_k = dist[k];

  const T * const start = t1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * self_i = start + init;
  const T * self_j = t2 + l * l2_size + j * m + init;

  T * res_i = res + l * l_size + (r1 * j + i) * m + init;

  for (; self_i < end; self_i += stride, self_j += stride, res_i += stride) {
    T res = grad_k * sign(*self_i - *self_j);
    res = res + res;
    MsAtomicAdd(res_i, res);
  }
}

//less than 2
template <typename T>
__global__ void CdistGradLessthanTwo(T *grad, T *dist, T *t1, T *t2, T *res, double p, int64_t r1, int64_t r2, int64_t m,
                             int64_t count, size_t r_size, int64_t l1_size, int64_t l2_size) {
  const int y = (blockIdx.y * gridDim.z + blockIdx.z) * blockDim.y + threadIdx.y;
  const int init = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= count || init >= m) {
    return;
  }
  const int l = y / r_size;
  const int k = y % r_size;
  const int stride = blockDim.x * gridDim.x;
  const int l_size = r_size * m;

  int64_t i = k / r2;
  int64_t j = k % r2;

  const float grad_k = static_cast<float>(grad[k]);
  const float dist_k = static_cast<float>(dist[k]);

  const T * const start = t1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * self_i = start + init;
  const T * self_j = t2 + l * l2_size + j * m + init;

  T * res_i = res + l * l_size + (r1 * j + i) * m + init;

  for (; self_i < end; self_i += stride, self_j += stride, res_i += stride) {
    float res;
    const float diff = static_cast<float>(*self_i - *self_j);
    if ((dist_k) == (0.0) || (diff == 0.0 && p < 1)) {
      res = 0;
    } else {
      res = (sign(diff) * std::pow(std::abs(diff), p - 1) * (grad_k) / std::pow(dist_k, p - 1));
    }
    MsAtomicAdd(res_i, static_cast<T>(res));
  }
}

//2
template <typename T>
__global__ void CdistGradTwo(T *grad, T *dist, T *t1, T *t2, T *res, double p, int64_t r1, int64_t r2, int64_t m,
                             int64_t count, size_t r_size, int64_t l1_size, int64_t l2_size) {
  const int y = (blockIdx.y * gridDim.z + blockIdx.z) * blockDim.y + threadIdx.y;
  const int init = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= count || init >= m) {
    return;
  }
  const int l = y / r_size;
  const int k = y % r_size;
  const int stride = blockDim.x * gridDim.x;
  const int l_size = r_size * m;

  int64_t i = k / r2;
  int64_t j = k % r2;

  const T grad_k = grad[k];
  const T dist_k = dist[k];

  const T * const start = t1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * self_i = start + init;
  const T * self_j = t2 + l * l2_size + j * m + init;

  T * res_i = res + l * l_size + (r1 * j + i) * m + init;

  for (; self_i < end; self_i += stride, self_j += stride, res_i += stride) {
    float res = 0;
    if (dist_k != static_cast<T>(0.0) ) {
        res = grad_k * (*self_i - *self_j) / dist_k;
    }
    MsAtomicAdd(res_i, static_cast<T>(res));
  }
}

//P
template <typename T>
__global__ void CdistGradP(T *grad, T *dist, T *t1, T *t2, T *res, double p, int64_t r1, int64_t r2, int64_t m,
                             int64_t count, size_t r_size, int64_t l1_size, int64_t l2_size) {
  const int y = (blockIdx.y * gridDim.z + blockIdx.z) * blockDim.y + threadIdx.y;
  const int init = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= count || init >= m) {
    return;
  }
  const int l = y / r_size;
  const int k = y % r_size;
  const int stride = blockDim.x * gridDim.x;
  const int l_size = r_size * m;

  int64_t i = k / r2;
  int64_t j = k % r2;

  const float grad_k = static_cast<float>(grad[k]);
  const float dist_k = static_cast<float>(dist[k]);

  const T * const start = t1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * self_i = start + init;
  const T * self_j = t2 + l * l2_size + j * m + init;

  T * res_i = res + l * l_size + (r1 * j + i) * m + init;

  for (; self_i < end; self_i += stride, self_j += stride, res_i += stride) {
    float res = 0;
    const float diff = static_cast<float>(*self_i - *self_j);
    if (dist_k != (0.0) ) {
        res = diff * std::pow(std::abs(diff), p - 2) * grad_k / std::pow(dist_k, p - 1);
    }
    MsAtomicAdd(res_i, static_cast<T>(res));
  }
}

//INF
template <typename T>
__global__ void CdistGradInf(T *grad, T *dist, T *t1, T *t2, T *res, double p, int64_t r1, int64_t r2, int64_t m,
                             int64_t count, size_t r_size, int64_t l1_size, int64_t l2_size) {
  const int y = (blockIdx.y * gridDim.z + blockIdx.z) * blockDim.y + threadIdx.y;
  const int init = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= count || init >= m) {
    return;
  }
  const int l = y / r_size;
  const int k = y % r_size;
  const int stride = blockDim.x * gridDim.x;
  const int l_size = r_size * m;

  int64_t i = k / r2;
  int64_t j = k % r2;

  const float grad_k = static_cast<float>(grad[k]);
  const float dist_k = static_cast<float>(dist[k]);

  const T * const start = t1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * self_i = start + init;
  const T * self_j = t2 + l * l2_size + j * m + init;

  T * res_i = res + l * l_size + (r1 * j + i) * m + init;

  for (; self_i < end; self_i += stride, self_j += stride, res_i += stride) {
    float diff = static_cast<float>(*self_i - *self_j);
    float res = grad_k * sign(diff) * (std::abs(diff) == (dist_k));
    MsAtomicAdd(res_i, static_cast<T>(res));
  }
}

//CAL
template <typename T>
void CalCdistGrad(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start, int64_t m, double p, int64_t r1, int64_t r2, int64_t batch, const uint32_t &device_id,
                  cudaStream_t cuda_stream) {
  // if (p == 0.0 || grad_start->numel() == 0 || t1_start->numel() == 0 || t2_start->numel() == 0) {
  //   res_start->fill_(0);
  //   return;
  // }

  const int block_x = 64;
  const int block_y = 16;
  const int grid_x = (m + block_x * 8 - 1) / (block_x * 8);

  const int64_t count = out_size;
  const int64_t grid_temp = (count + block_y - 1) / block_y;

  const int grid_y = (grid_temp - 1) / 65535 + 1;
  const int grid_z = (grid_temp - 1) / grid_y + 1;

  const dim3 grid(grid_x, grid_y, grid_z);
  const dim3 block(block_x, block_y);

  const int64_t r_size = r1 * r2;
  

  if (std::isinf(p)) {
    CdistGradInf<T><<<grid, block, 0, cuda_stream>>>(grad_start, dist_start, t1_start, t2_start, res_start, p, r1, r2, m, count, 
                                                     r_size, l1_size, l2_size);
  } else if (p == 1.0) {
    CdistGradOne<T><<<grid, block, 0, cuda_stream>>>(grad_start, dist_start, t1_start, t2_start, res_start, p, r1, r2, m, count,
                                                     r_size, l1_size, l2_size);
  } else if (p < 2.0) {
    CdistGradLessthanTwo<T><<<grid, block, 0, cuda_stream>>>(grad_start, dist_start, t1_start, t2_start, res_start, p, r1, r2, m, 
                                                             count, r_size, l1_size, l2_size);
  } else if (p == 2.0) {
    CdistGradTwo<T><<<grid, block, 0, cuda_stream>>>(grad_start, dist_start, t1_start, t2_start, res_start, p, r1, r2, m, count,
                                                     r_size, l1_size, l2_size);
  } else {
    CdistGradP<T><<<grid, block, 0, cuda_stream>>>(grad_start, dist_start, t1_start, t2_start, res_start, p, r1, r2, m, count,
                                                   r_size, l1_size, l2_size);
  }
  
  
  return;
}


template
CUDA_LIB_EXPORT void CalCdistGrad<half>(size_t out_size, int64_t l1_size, int64_t l2_size, half *grad_start,
                                        half *dist_start, half *t1_start, half *t2_start, half *res_start,
                                        int64_t m, double p, int64_t r1, int64_t r2, int64_t batch,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdistGrad<float>(size_t out_size, int64_t l1_size, int64_t l2_size, float *grad_start,
                                         float *dist_start, float *t1_start, float *t2_start, float *res_start,
                                         int64_t m, double p, int64_t r1, int64_t r2, int64_t batch,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdistGrad<double>(size_t out_size, int64_t l1_size, int64_t l2_size, double *grad_start,
                                          double *dist_start, double *t1_start, double *t2_start, double *res_start,
                                          int64_t m, double p, int64_t r1, int64_t r2, int64_t batch,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
