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
void CdistZeroNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const auto *a = reinterpret_cast<const T *>(in_data0);
  const auto *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    auto x = std::abs(a[i] - b[i]);
    result += std::min(std::ceil(x), 1.0f);
  }
  *c = result;
}

template <typename T>
__global__ void CdistZero(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t start, int64_t end) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    auto res = 0;
    for (int64_t b_i = 0; b_i < end - start; b_i++) {
      for (int64_t p_i = 0; p_i < r0; p_i++) {
        auto in_data_tmp1 = in_data1;
        for (int64_t r_i = 0; r_i < r1; r_i++) {
          CdistZeroNormalcompute(in_data0, in_data_tmp1, &(out_data[r_i]), m, p);
          in_data_tmp1 = in_data_tmp1 + m;
        }
        in_data0 = in_data0 + m;
        res = res + r1;
      }
      in_data1 = in_data1 + r1 * m;
    }
    out_data[pos] = static_cast<T>(res);
  }
}


//ONE
template <typename T>
void CdistOneNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const auto *a = reinterpret_cast<const T *>(in_data0);
  const auto *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    auto x = std::abs(a[i] - b[i]);
    result += x;
  }
  *c = result;
}

template <typename T>
__global__ void CdistOne(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t start, int64_t end) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    auto res = 0;
    for (int64_t b_i = 0; b_i < end - start; b_i++) {
      for (int64_t p_i = 0; p_i < r0; p_i++) {
        auto in_data_tmp1 = in_data1;
        for (int64_t r_i = 0; r_i < r1; r_i++) {
          CdistOneNormalcompute(in_data0, in_data_tmp1, &(out_data[r_i]), m, p);
          in_data_tmp1 = in_data_tmp1 + m;
        }
        in_data0 = in_data0 + m;
        res = res + r1;
      }
      in_data1 = in_data1 + r1 * m;
    }
    out_data[pos] = static_cast<T>(res);
  }
}


//TWO
template <typename T>
void CdistTwoNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const auto *a = reinterpret_cast<const T *>(in_data0);
  const auto *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    auto x = std::abs(a[i] - b[i]);
    result += x * x;
  }
  result = std::sqrt(result);
  *c = result;
}

template <typename T>
__global__ void CdistTwo(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t start, int64_t end) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    auto res = 0;
    for (int64_t b_i = 0; b_i < end - start; b_i++) {
      for (int64_t p_i = 0; p_i < r0; p_i++) {
        auto in_data_tmp1 = in_data1;
        for (int64_t r_i = 0; r_i < r1; r_i++) {
          CdistTwoNormalcompute(in_data0, in_data_tmp1, &(out_data[r_i]), m, p);
          in_data_tmp1 = in_data_tmp1 + m;
        }
        in_data0 = in_data0 + m;
        res = res + r1;
      }
      in_data1 = in_data1 + r1 * m;
    }
    out_data[pos] = static_cast<T>(res);
  }
}


//NORMAL
template <typename T>
void CdistPNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const auto *a = reinterpret_cast<const T *>(in_data0);
  const auto *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    auto x = std::abs(a[i] - b[i]);
    result += std::pow(x, p);
  }
  *c = std::pow(result, 1.0 / p);
}

template <typename T>
__global__ void CdistP(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t start, int64_t end) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    auto res = 0;
    for (int64_t b_i = 0; b_i < end - start; b_i++) {
      for (int64_t p_i = 0; p_i < r0; p_i++) {
        auto in_data_tmp1 = in_data1;
        for (int64_t r_i = 0; r_i < r1; r_i++) {
          CdistPNormalcompute(in_data0, in_data_tmp1, &(out_data[r_i]), m, p);
          in_data_tmp1 = in_data_tmp1 + m;
        }
        in_data0 = in_data0 + m;
        res = res + r1;
      }
      in_data1 = in_data1 + r1 * m;
    }
    out_data[pos] = static_cast<T>(res);
  }
}


//INF
template <typename T>
void CdistInfNormalcompute(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p) {
  const auto *a = reinterpret_cast<const T *>(in_data0);
  const auto *b = reinterpret_cast<const T *>(in_data1);
  auto *c = reinterpret_cast<T *>(out_data);
  T result = 0;
  for (int64_t i = 0; i < m; i++) {
    auto x = std::abs(a[i] - b[i]);
    result = std::max(result, x);
  }
  *c = result;
}

template <typename T>
__global__ void CdistInf(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1,
                          int64_t m, double p, int64_t start, int64_t end) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < out_size; pos += blockDim.x * gridDim.x) {
    auto res = 0;
    for (int64_t b_i = 0; b_i < end - start; b_i++) {
      for (int64_t p_i = 0; p_i < r0; p_i++) {
        auto in_data_tmp1 = in_data1;
        for (int64_t r_i = 0; r_i < r1; r_i++) {
          CdistInfNormalcompute(in_data0, in_data_tmp1, &(out_data[r_i]), m, p);
          in_data_tmp1 = in_data_tmp1 + m;
        }
        in_data0 = in_data0 + m;
        res = res + r1;
      }
      in_data1 = in_data1 + r1 * m;
    }
    out_data[pos] = static_cast<T>(res);
  }
}

bool checkinf(const double p)  {
  return (p >= INT_MAX || p <= -INT_MAX);
}


//CAL
template <typename T>
void CalPDist(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1, int64_t m, double p,
              int64_t start, int64_t end, const uint32_t &device_id, cudaStream_t cuda_stream) {
  std::pair<int64_t, int64_t> *host_pos_to_row;
  cudaMalloc((void**) &host_pos_to_row, sizeof(std::pair<int64_t, int64_t>) * y_size);
  cudaMemcpy(host_pos_to_row, &pos_to_row[0], sizeof(std::pair<int64_t, int64_t>)*y_size,cudaMemcpyHostToDevice);
  if (p == 0.0) {
    CdistZero<T><<<CUDA_BLOCKS(device_id, y_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, *in_data0,
                                                                          *in_data1, *out_data, r0, r1, m, p, start, end);
  } else if (checkinf(p)) {
    CdistInf<T><<<CUDA_BLOCKS(device_id, y_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, *in_data0,
                                                                          *in_data1, *out_data, r0, r1, m, p, start, end);
  } else if (p == 1.0) {
    CdistOne<T><<<CUDA_BLOCKS(device_id, y_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, *in_data0,
                                                                          *in_data1, *out_data, r0, r1, m, p, start, end);
  } else if (p == 2.0) {
    CdistTwo<T><<<CUDA_BLOCKS(device_id, y_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, *in_data0,
                                                                          *in_data1, *out_data, r0, r1, m, p, start, end);
  } else {
    CdistP<T><<<CUDA_BLOCKS(device_id, y_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(out_size, *in_data0,
                                                                          *in_data1, *out_data, r0, r1, m, p, start, end);
  }
  cudaFree(host_pos_to_row);
  return;
}


template
CUDA_LIB_EXPORT void CalCdist<half>(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1, int64_t m,
                              double p, int64_t start, int64_t end, const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<float>(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1, int64_t m,
                              double p, int64_t start, int64_t end, const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<double>(size_t out_size, auto *in_data0, auto *in_data1, auto *out_data, int64_t r0, int64_t r1, int64_t m,
                              double p, int64_t start, int64_t end, const uint32_t &device_id, cudaStream_t cuda_stream);

