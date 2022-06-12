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

#include "cdist_impl.cuh"
#include <math.h>
#include <cmath>


//ZERO
template <typename T>
__device__ void CdistZeroNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const T *a = reinterpret_cast<const T *>(in_data0);
  const T *b = reinterpret_cast<const T *>(in_data1);
  T *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    double num_1 = static_cast<double>(a[i]);
    double num_2 = static_cast<double>(b[i]);
    auto x = std::abs(num_1-num_2);
    auto tmp = std::ceil(x);
    float result_d = static_cast<float>(tmp);
    result += std::min(std::ceil(result_d), 1.0f);
  }
  *c = result;
}

template <typename T>
__global__ void CdistZero(size_t out_size, T *in_data0, T *in_data1, T *out_data, T *out_data_t,  int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t batch) {
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < r0; p_i++) {
      auto in_data_tmp1 = in_data1;
      for (int64_t r_i = 0; r_i < r1; r_i++) {
        CdistZeroNormalcompute<T>(in_data0, in_data_tmp1, &(out_data_t[r_i]), m, p);
        in_data_tmp1 = in_data_tmp1 + m;
      }
      in_data0 = in_data0 + m;
      out_data_t = out_data_t + r1;
    }
    in_data1 = in_data1 + r1 * m;
  }
  int i=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    out_data[pos] = out_data_t[i];
    i++;
  }
}


//ONE
template <typename T>
__device__ void CdistOneNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const T *a = reinterpret_cast<const T *>(in_data0);
  const T *b = reinterpret_cast<const T *>(in_data1);
  T *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    double num_1 = static_cast<double>(a[i]);
    double num_2 = static_cast<double>(b[i]);
    T x = std::abs(num_1-num_2);
    result += x;
  }
  *c = result;
}

template <typename T>
__global__ void CdistOne(size_t out_size, T *in_data0, T *in_data1, T *out_data, T *out_data_t,  int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t batch) {
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < r0; p_i++) {
      auto in_data_tmp1 = in_data1;
      for (int64_t r_i = 0; r_i < r1; r_i++) {
        CdistOneNormalcompute<T>(in_data0, in_data_tmp1, &(out_data_t[r_i]), m, p);
        in_data_tmp1 = in_data_tmp1 + m;
      }
      in_data0 = in_data0 + m;
      out_data_t = out_data_t + r1;
    }
    in_data1 = in_data1 + r1 * m;
  }
  int i=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    out_data[pos] = out_data_t[i];
    i++;
  }
}


//TWO
template <typename T>
__device__ void CdistTwoNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const T *a = reinterpret_cast<const T *>(in_data0);
  const T *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    double num_1 = static_cast<double>(a[i]);
    double num_2 = static_cast<double>(b[i]);
    T x = std::abs(num_1-num_2);
    result += x * x;
  }
  double result_d = static_cast<double>(result);
  auto res = std::sqrt(result_d);
  *c = res;
}

template <typename T>
__global__ void CdistTwo(size_t out_size, T *in_data0, T *in_data1, T *out_data, T *out_data_t,  int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t batch) {
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < r0; p_i++) {
      auto in_data_tmp1 = in_data1;
      for (int64_t r_i = 0; r_i < r1; r_i++) {
        CdistTwoNormalcompute<T>(in_data0, in_data_tmp1, &(out_data_t[r_i]), m, p);
        in_data_tmp1 = in_data_tmp1 + m;
      }
      in_data0 = in_data0 + m;
      out_data_t = out_data_t + r1;
    }
    in_data1 = in_data1 + r1 * m;
  }
  int i=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    out_data[pos] = out_data_t[i];
    i++;
  }
}


//NORMAL
template <typename T>
__device__ void CdistPNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const T *a = reinterpret_cast<const T *>(in_data0);
  const T *b = reinterpret_cast<const T *>(in_data1);
  T *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    double num_1 = static_cast<double>(a[i]);
    double num_2 = static_cast<double>(b[i]);
    T x = std::abs(num_1-num_2);
    result += std::pow(x, p);
  }
  double result_d = static_cast<double>(result);
  *c = std::pow(result_d, 1.0 / p);
}

template <typename T>
__global__ void CdistP(size_t out_size, T *in_data0, T *in_data1, T *out_data, T *out_data_t,  int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t batch) {
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < r0; p_i++) {
      auto in_data_tmp1 = in_data1;
      for (int64_t r_i = 0; r_i < r1; r_i++) {
        CdistPNormalcompute<T>(in_data0, in_data_tmp1, &(out_data_t[r_i]), m, p);
        in_data_tmp1 = in_data_tmp1 + m;
      }
      in_data0 = in_data0 + m;
      out_data_t = out_data_t + r1;
    }
    in_data1 = in_data1 + r1 * m;
  }
  int i=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    out_data[pos] = out_data_t[i];
    i++;
  }
}


//INF
template <typename T>
__device__ void CdistInfNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const T *a = reinterpret_cast<const T *>(in_data0);
  const T *b = reinterpret_cast<const T *>(in_data1);
  T *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    double num_1 = static_cast<double>(a[i]);
    double num_2 = static_cast<double>(b[i]);
    T x = std::abs(num_1-num_2);
    result = std::max(result, x);
  }
  *c = result;
}

template <typename T>
__global__ void CdistInf(size_t out_size, T *in_data0, T *in_data1, T *out_data, T *out_data_t, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t batch) {
  for (int64_t b_i = 0; b_i < batch; b_i++) {
    for (int64_t p_i = 0; p_i < r0; p_i++) {
      auto in_data_tmp1 = in_data1;
      for (int64_t r_i = 0; r_i < r1; r_i++) {
        CdistInfNormalcompute<T>(in_data0, in_data_tmp1, &(out_data_t[r_i]), m, p);
        in_data_tmp1 = in_data_tmp1 + m;
      }
      in_data0 = in_data0 + m;
      out_data_t = out_data_t + r1;
    }
    in_data1 = in_data1 + r1 * m;
  }
  int i=0;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    out_data[pos] = out_data_t[i];
    i++;
  }
}

bool checkinf(const double p)  {
  return (p >= INT_MAX || p <= -INT_MAX);
}


//CAL
template <typename T>
void CalCdist(size_t out_size, T *in_data0, T *in_data1, T *out_data, int64_t r0, int64_t r1, int64_t m, double p,
              int64_t batch, const uint32_t &device_id, cudaStream_t cuda_stream) {
  T *out_data_t;
  cudaMalloc((void**) &out_data_t, sizeof(T) * out_size);
  memset(out_data_t, 0, out_size * sizeof(T));
  if (p == 0.0) {
    CdistZero<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, in_data0,
                                                                 in_data1, out_data, out_data_t, r0, r1, m, p, batch);
  }  else if (checkinf(p)) {
    CdistInf<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, in_data0,
                                                                 in_data1, out_data, out_data_t, r0, r1, m, p, batch);
  } else if (p == 1.0) {
    CdistOne<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, in_data0,
                                                                 in_data1, out_data, out_data_t, r0, r1, m, p, batch);
  } else if (p == 2.0) {
    CdistTwo<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, in_data0,
                                                                 in_data1, out_data, out_data_t, r0, r1, m, p, batch);
  } else {
    CdistP<T><<<CUDA_BLOCKS(device_id, out_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, in_data0,
                                                                 in_data1, out_data, out_data_t, r0, r1, m, p, batch);
  }
  cudaFree(out_data_t);
  return;
}


template
CUDA_LIB_EXPORT void CalCdist<half>(size_t out_size, half *in_data0, half *in_data1, half *out_data, int64_t r0,
                                    int64_t r1, int64_t m, double p, int64_t batch,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<float>(size_t out_size, float *in_data0, float *in_data1, float *out_data, int64_t r0,
                                     int64_t r1, int64_t m, double p, int64_t batch,
                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<double>(size_t out_size, double *in_data0, double *in_data1, double *out_data, int64_t r0,
                                      int64_t r1, int64_t m, double p, int64_t batch,
                                      const uint32_t &device_id, cudaStream_t cuda_stream);

