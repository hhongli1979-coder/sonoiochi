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
#include <math.h>
#include <cmath>

__device__ inline float DistSign(float val) {
  return std::min(std::max(0.f, std::ceil(val)), (1.f)) + std::min(std::max((-1.f), std::floor(val)), (0.f));
}

//ONE
template <typename T>
__device__ float CdistOneNormalcompute(T diff, T grad, T dist, double p) {
  float grad_ = static_cast<float>(grad);
  float diff_ = static_cast<float>(diff);
  return grad_ * DistSign(diff_);
}

template <typename T>
__global__ void CdistGradOne(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start,T *res_start_t, int64_t m, double p, int64_t batch) {
  const T *i = t1_start;
  const T *j = t2_start;
  T *res_l = res_start_t;
  for (T *res_end = res_start_t + m; res_l != res_end; i += 1, j += 1, res_l += 1) {
    const T *t1 = i;
    const T *t2 = j;
    T *res = res_l;
    const T *t1_end = t1 + l1_size;
    const T *t2_end = t2 + l2_size;
    auto grad_k = grad_start;
    auto dist_k = dist_start;
    for (int64_t l = 0; l < batch; l++) {
      for (; t1 != t1_end; t1 += m, res += m) {
        T t1_tmp = *t1;
        T res_tmp = *res;
        for (const T *t2_curr = t2; t2_curr != t2_end; t2_curr += m, grad_k += 1, dist_k += 1) {
          auto diff = t1_tmp - *t2_curr;
          float comp_res = CdistOneNormalcompute(diff, (*grad_k), (*dist_k), p);
          T res_curr = static_cast<T>(comp_res);
          res_tmp = res_tmp + res_curr;
        }
        *res = res_tmp;
      }
      t1_end += l1_size;
      t2_end += l2_size;
      t2 += l2_size;
    }
  }
  int k=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    res_start[pos] = res_start_t[k];
    k++;
  }
}

//LESS THAN TWO
template <typename T>
__device__ float CdistLessTwoNormalcompute(T diff, T grad, T dist, double p) {
  float grad_ = static_cast<float>(grad);
  float diff_ = static_cast<float>(diff);
  float dist_ = static_cast<float>(dist);
  if (diff_ == 0.0 || p < 1.0) {
    return 0.f;
  }
  return (DistSign(diff_) * std::pow(std::abs(diff_), (p - 1)) * grad_ / std::pow(dist_, (p - 1)));
}

template <typename T>
__global__ void CdistGradLessTwo(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start,T *res_start_t, int64_t m, double p, int64_t batch) {
  const T *i = t1_start;
  const T *j = t2_start;
  T *res_l = res_start_t;
  for (T *res_end = res_start_t + m; res_l != res_end; i += 1, j += 1, res_l += 1) {
    const T *t1 = i;
    const T *t2 = j;
    T *res = res_l;
    const T *t1_end = t1 + l1_size;
    const T *t2_end = t2 + l2_size;
    auto grad_k = grad_start;
    auto dist_k = dist_start;
    for (int64_t l = 0; l < batch; l++) {
      for (; t1 != t1_end; t1 += m, res += m) {
        T t1_tmp = *t1;
        T res_tmp = *res;
        for (const T *t2_curr = t2; t2_curr != t2_end; t2_curr += m, grad_k += 1, dist_k += 1) {
          auto diff = t1_tmp - *t2_curr;
          float comp_res = CdistLessTwoNormalcompute(diff, (*grad_k), (*dist_k), p);
          T res_curr = static_cast<T>(comp_res);
          res_tmp = res_tmp + res_curr;
        }
        *res = res_tmp;
      }
      t1_end += l1_size;
      t2_end += l2_size;
      t2 += l2_size;
    }
  }
  int k=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    res_start[pos] = res_start_t[k];
    k++;
  }
}

//TWO
template <typename T>
__device__ float CdistTwoNormalcompute(T diff, T grad, T dist, float p) {
  float grad_ = static_cast<float>(grad);
  float diff_ = static_cast<float>(diff);
  float dist_ = static_cast<float>(dist);
  return dist_ == 0.0 ? 0.f : grad_ * diff_ / dist_;
}

template <typename T>
__global__ void CdistGradTwo(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start,T *res_start_t, int64_t m, double p, int64_t batch) {
  const T *i = t1_start;
  const T *j = t2_start;
  T *res_l = res_start_t;
  for (T *res_end = res_start_t + m; res_l != res_end; i += 1, j += 1, res_l += 1) {
    const T *t1 = i;
    const T *t2 = j;
    T *res = res_l;
    const T *t1_end = t1 + l1_size;
    const T *t2_end = t2 + l2_size;
    auto grad_k = grad_start;
    auto dist_k = dist_start;
    for (int64_t l = 0; l < batch; l++) {
      for (; t1 != t1_end; t1 += m, res += m) {
        T t1_tmp = *t1;
        T res_tmp = *res;
        for (const T *t2_curr = t2; t2_curr != t2_end; t2_curr += m, grad_k += 1, dist_k += 1) {
          auto diff = t1_tmp - *t2_curr;
          float comp_res = CdistTwoNormalcompute(diff, (*grad_k), (*dist_k), p);
          T res_curr = static_cast<T>(comp_res);
          res_tmp = res_tmp + res_curr;
        }
        *res = res_tmp;
      }
      t1_end += l1_size;
      t2_end += l2_size;
      t2 += l2_size;
    }
  }
  int k=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    res_start[pos] = res_start_t[k];
    k++;
  }
}

//INF
template <typename T>
__device__ float CdistInfNormalcompute(T diff, T grad, T dist, float p) {
  float grad_ = static_cast<float>(grad);
  float diff_ = static_cast<float>(diff);
  float dist_ = static_cast<float>(dist);
  return grad_ * DistSign(diff_) * (1 - std::min(1.f, std::ceil(std::abs(std::abs(diff_) - dist_))));
}

template <typename T>
__global__ void CdistGradInf(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start,T *res_start_t, int64_t m, double p, int64_t batch) {
  const T *i = t1_start;
  const T *j = t2_start;
  T *res_l = res_start_t;
  for (T *res_end = res_start_t + m; res_l != res_end; i += 1, j += 1, res_l += 1) {
    const T *t1 = i;
    const T *t2 = j;
    T *res = res_l;
    const T *t1_end = t1 + l1_size;
    const T *t2_end = t2 + l2_size;
    auto grad_k = grad_start;
    auto dist_k = dist_start;
    for (int64_t l = 0; l < batch; l++) {
      for (; t1 != t1_end; t1 += m, res += m) {
        T t1_tmp = *t1;
        T res_tmp = *res;
        for (const T *t2_curr = t2; t2_curr != t2_end; t2_curr += m, grad_k += 1, dist_k += 1) {
          auto diff = t1_tmp - *t2_curr;
          float comp_res = CdistInfNormalcompute(diff, (*grad_k), (*dist_k), p);
          T res_curr = static_cast<T>(comp_res);
          res_tmp = res_tmp + res_curr;
        }
        *res = res_tmp;
      }
      t1_end += l1_size;
      t2_end += l2_size;
      t2 += l2_size;
    }
  }
  int k=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    res_start[pos] = res_start_t[k];
    k++;
  }
}

//P
template <typename T>
__device__ float CdistPNormalcompute(T diff, T grad, T dist, float p) {
  float grad_ = static_cast<float>(grad);
  float diff_ = static_cast<float>(diff);
  float dist_ = static_cast<float>(dist);
  float result;
  if (dist_ == 0.0) {
    result = 0.f;
  } else {
    result = diff_ * std::pow(std::abs(diff_), (p - 2)) * grad_ / std::pow(dist_, (p - 1));
  }
  return result;
}

template <typename T>
__global__ void CdistGradP(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start,T *res_start_t, int64_t m, double p, int64_t batch) {
  const T *i = t1_start;
  const T *j = t2_start;
  T *res_l = res_start_t;
  for (T *res_end = res_start_t + m; res_l != res_end; i += 1, j += 1, res_l += 1) {
    const T *t1 = i;
    const T *t2 = j;
    T *res = res_l;
    const T *t1_end = t1 + l1_size;
    const T *t2_end = t2 + l2_size;
    auto grad_k = grad_start;
    auto dist_k = dist_start;
    for (int64_t l = 0; l < batch; l++) {
      for (; t1 != t1_end; t1 += m, res += m) {
        T t1_tmp = *t1;
        T res_tmp = *res;
        for (const T *t2_curr = t2; t2_curr != t2_end; t2_curr += m, grad_k += 1, dist_k += 1) {
          auto diff = t1_tmp - *t2_curr;
          float comp_res = CdistPNormalcompute(diff, (*grad_k), (*dist_k), p);
          T res_curr = static_cast<T>(comp_res);
          res_tmp = res_tmp + res_curr;
        }
        *res = res_tmp;
      }
      t1_end += l1_size;
      t2_end += l2_size;
      t2 += l2_size;
    }
  }
  int k=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    res_start[pos] = res_start_t[k];
    k++;
  }
}


//CAL
template <typename T>
void CalCdistGrad(size_t out_size, int64_t l1_size, int64_t l2_size, T *grad_start, T *dist_start, T *t1_start,
                  T *t2_start, T *res_start, int64_t m, double p, int64_t batch, const uint32_t &device_id,
                  cudaStream_t cuda_stream) {
  T *res_start_t;
  cudaMalloc((void**) &res_start_t, sizeof(T) * out_size);
  memset(res_start_t, 0, out_size * sizeof(T));
  if (std::isinf(p)) {
    CdistGradInf<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
                       l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  } else if (p == 1.0) {
    CdistGradOne<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
                       l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  } else if (p < 2.0) {
    CdistGradLessTwo<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
                       l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  } else if (p == 2.0) {
    CdistGradTwo<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
                       l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  } else {
    CdistGradP<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
                       l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  }
  // CdistGradOne<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, l1_size,
  //                      l2_size, grad_start, dist_start, t1_start, t2_start, res_start, res_start_t, m, p, batch);
  // cudaFree(res_start_t);
  return;
}


template
CUDA_LIB_EXPORT void CalCdistGrad<half>(size_t out_size, int64_t l1_size, int64_t l2_size, half *grad_start,
                                        half *dist_start, half *t1_start, half *t2_start, half *res_start,
                                        int64_t m, double p, int64_t batch,
                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdistGrad<float>(size_t out_size, int64_t l1_size, int64_t l2_size, float *grad_start,
                                          float *dist_start, float *t1_start, float *t2_start, float *res_start,
                                         int64_t m, double p, int64_t batch,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdistGrad<double>(size_t out_size, int64_t l1_size, int64_t l2_size, double *grad_start,
                                          double *dist_start, double *t1_start, double *t2_start, double *res_start,
                                          int64_t m, double p, int64_t batch,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
