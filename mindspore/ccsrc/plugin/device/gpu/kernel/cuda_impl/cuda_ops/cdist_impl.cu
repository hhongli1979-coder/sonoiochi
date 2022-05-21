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

#include "tril_triu_impl.cuh"
#include <math.h>
#include <cmath>

template <typename T>
struct dists {

  static __forceinline__ __device__ T sign(T val) {
    return (0 < val) - (val < 0);
  }

  // Zero norm
  struct zero {
    static __forceinline__ __device__ void inc(T& agg, const T diff, const T /*p*/) { agg += diff != 0.0; }
    static __forceinline__ __device__ T finish(const T agg, const T /*p*/) { return agg; }
    static __forceinline__ __device__ void agg(T& update, const T other) { update += other; }
  };

  // One norm
  struct one {
    static __forceinline__ __device__ void inc(T& agg, const T diff, const T /*p*/) { agg += diff; }
    static __forceinline__ __device__ T finish(const T agg, const T /*p*/) { return agg; }
    static __forceinline__ __device__ void agg(T& update, const T other) { update += other; }
    static __forceinline__ __device__ T backward(const T diff, const T grad, const T /*dist*/, const T /*p*/) { return grad * sign(diff); }
  };

  // Special case backward when p is less than two
  struct lt_two {
    static __forceinline__ __device__ T backward(const T diff, const T grad, const T dist, const T p) {
      return (dist == 0.0 || (diff == 0.0 && p < 1)) ? 0 : (sign(diff) * std::pow(std::abs(diff), p - 1) * grad / std::pow(dist, p - 1));
    }
  };

  // Two norm
  struct two {
    static __forceinline__ __device__ void inc(T& agg, const T diff, const T /*p*/) { agg += diff * diff; }
    static __forceinline__ __device__ T finish(const T agg, const T /*p*/) { return std::sqrt<T>(agg); }
    static __forceinline__ __device__ void agg(T& update, const T other) { update += other; }
    static __forceinline__ __device__ T backward(const T diff, const T grad, const T dist, const T /*p*/) {
                                                 return dist == 0.0 ? 0 : grad * diff / dist; }
  };

  // General p norm
  struct p {
    static __forceinline__ __device__ void inc(T& agg, const T diff, const T p) { agg += std::pow(diff, p); }
    static __forceinline__ __device__ T finish(const T agg, const T p) { return std::pow(agg, static_cast<T>(1) / p); }
    static __forceinline__ __device__ void agg(T& update, const T other) { update += other; }
    static __forceinline__ __device__ T backward(const T diff, const T grad, const T dist, const T p) {
           return dist == 0.0 ? 0 : diff * std::pow(std::abs(diff), p - 2) * grad / std::pow(dist, p - 1); }
  };

  // Inf norm
  struct inf {
    static __forceinline__ __device__ void inc(T& agg, const T diff, const T /*p*/) { if (diff > agg) { agg = diff; } }
    static __forceinline__ __device__ T finish(const T agg, const T /*p*/) { return agg; }
    static __forceinline__ __device__ void agg(T& update, const T other) { if (other > update) { update = other; } }
    static __forceinline__ __device__ T backward(const T diff, const T grad, const T dist, const T /*p*/) {
                                                 return grad * sign(diff) * (std::abs(diff) == dist); }
  };

};

template <typename T, typename F>
__device__ static inline T reduce_agg(T agg) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    F::agg(agg, WARP_SHFL_DOWN(agg, offset));
  }

  __shared__ T shared[forward_threads];
  int lane = threadIdx.x % warpSize;
  int warp_id = threadIdx.x / warpSize;
  if (lane == 0) {
    shared[warp_id] = agg;
  }

  __syncthreads();
  agg = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : 0.0;
  if (warp_id == 0) {
    for (int offset = blockDim.x / warpSize / 2; offset > 0; offset /= 2) {
      F::agg(agg, WARP_SHFL_DOWN(agg, offset));
    }
  }
  return agg;
}

template <typename T>
void CalCdist(const size_t size, T *result, const T *x1, const T *x2, double p, const uint32_t &device_id,
              cudaStream_t cuda_stream) {
  const int64_t r1 = x1.size(-2);
  const int64_t r2 = x2.size(-2);
  const int64_t m = x1.size(-1);
  const int64_t r_size = r1 * r2;
  const int64_t l1_size = r1 * m;
  const int64_t l2_size = r2 * m;

  if (p == 0.0) {
    cdist_kernel_cuda_impl<T, dists<T>::zero><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    result, x1, x2, p, r2, m, r_size, l1_size, l2_size);
  } else if (p == 1.0) {
    cdist_kernel_cuda_impl<T, dists<T>::one><<<gCUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    result, x1, x2, p, r2, m, r_size, l1_size, l2_size);
  } else if (p == 2.0) {
    cdist_kernel_cuda_impl<T, dists<T>::two><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    result, x1, x2, p, r2, m, r_size, l1_size, l2_size);
  } else if (std::isinf(p)) {
    cdist_kernel_cuda_impl<T, dists<T>::inf><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    result, x1, x2, p, r2, m, r_size, l1_size, l2_size);
  } else {
    cdist_kernel_cuda_impl<T, dists<T>::p><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    result, x1, x2, p, r2, m, r_size, l1_size, l2_size);
  }
  return;
}

template <typename T, typename F>
__global__ void cdist_kernel_cuda_impl(T *result, const T *x1, const T *x2, double p, const int64_t r2, const int64_t m,
                                       const int64_t r_size, const int64_t l1_size, const int64_t l2_size) {
  const int64_t l = blockIdx.x / r_size;
  const int64_t k = blockIdx.x % r_size;
  const int64_t i = k / r2;
  const int64_t j = k % r2;
  const int stride = blockDim.x;

  const T * const start = x1 + l * l1_size + i * m;
  const T * const end = start + m;
  const T * a = start + threadIdx.x;
  const T * b = x2 + l * l2_size + j * m + threadIdx.x;

  T agg = 0.0;
  for (; a < end; a += stride, b += stride) {
    F::inc(agg, std::abs(*a - *b), p);
  }
  agg = reduce_agg<T, F>(agg);
  if (threadIdx.x == 0) {
    result[blockIdx.x] = F::finish(agg, p);
  }
  return;
}


template
CUDA_LIB_EXPORT void CalCdist<half>(const size_t size, Tensor& result, const Tensor& x1, const Tensor& x2, double p,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<float>(const size_t size, Tensor& result, const Tensor& x1, const Tensor& x2, double p,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<double>(const size_t size, Tensor& result, const Tensor& x1, const Tensor& x2, double p,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);

