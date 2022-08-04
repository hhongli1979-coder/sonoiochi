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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_UTILS_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_UTILS_IMPL_CUH_

#include <algorithm>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
namespace cuda {
namespace elementwise {
// An empirical parameter
// In the mainstream GPU architecture, the maximum number of registers per block is 64K,
// the maximum number of registers that can be used by each thread is 255.
// So, kThreadsPerBlock = 64 * 1024 / 255 = 256.
// Refer from https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities
typedef unsigned int uint;
constexpr uint kThreadsPerBlock = 256;
// An empirical parameter
constexpr uint kWaves = 32;
constexpr uint kStride = 2;

struct CudaConfig {
  int dev_{0};
  int sm_nums_{1};
  int max_threads_{1};
};

// Get some necessary hardware config.
inline cudaError_t GetCurrentConfig(CudaConfig *config) {
  // 1. Get current device.
  // 2. Get current sm_nums
  // 3. Get the maximum resident threads in per multiprocessor.
  int dev;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  int sm_nums;
  err = cudaDeviceGetAttribute(&sm_nums, cudaDevAttrMultiProcessorCount, dev);
  if (err != cudaSuccess) {
    return err;
  }
  int max_threads;
  err = cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
  if (err != cudaSuccess) {
    return err;
  }
  config->dev_ = dev;
  config->sm_nums_ = sm_nums;
  config->max_threads_ = max_threads;
  return err;
}

// Get best blocks basing on parallel data size for current hardware, adaptively.
inline uint GetBestBlocks(uint n, const CudaConfig &config) {
  uint best_blocks =
    std::max<uint>(1, std::min<uint>((n + kThreadsPerBlock - 1) / kThreadsPerBlock,
                                     config.sm_nums_ * config.max_threads_ / kThreadsPerBlock * kWaves));
  return best_blocks;
}

template <typename T, uint vec_size>
struct VectorizedTraitType {
  using type = typename std::aligned_storage<vec_size * sizeof(T), vec_size * sizeof(T)>::type;
};

template <typename T, uint vec_size>
using VectorizedType = typename VectorizedTraitType<T, vec_size>::type;

template <typename T, uint vec_size>
union Vec {
  static_assert(sizeof(VectorizedType<T, vec_size>) == sizeof(T) * vec_size, "data can not be aligned.");
  __device__ Vec() {}
  VectorizedType<T, vec_size> storage_;
  T elements_[vec_size];
};

template <typename T, uint vec_size>
struct alignas(sizeof(T) * vec_size) AlignVec {
  T elements_[vec_size];
};

constexpr uint kMaxVecBytes = 128 / 8;
constexpr uint kMaxVecSize = 8;

constexpr uint MsMin(uint a, uint b) { return a < b ? a : b; }

template <typename T>
constexpr uint VecSize() {
  return MsMin(kMaxVecBytes / sizeof(T), kMaxVecSize);
}

template <typename T, typename U, typename... Args>
constexpr uint VecSize() {
  return MsMin(VecSize<T>(), VecSize<U, Args...>());
}

template <typename T>
class CheckApply2 {
  typedef char apply_unit;
  struct apply_struct {
    char x_[2];
  };

  template <typename C>
  static apply_unit check(decltype(&C::Apply2));
  template <typename C>
  static apply_struct check(...);

 public:
  enum { value = sizeof(check<T>(0)) == sizeof(char) };
};

template <uint vec_size>
bool IsAligned() {
  return true;
}

template <uint vec_size, typename T, typename... Args>
bool IsAligned(const T *ptr, const Args *...others) {
  return reinterpret_cast<uintptr_t>(ptr) % sizeof(Vec<T, vec_size>) == 0 && IsAligned<vec_size, Args...>(others...);
}

template <uint vec_size, typename FunctorT, typename OUT, typename... IN>
__device__ typename std::enable_if<CheckApply2<FunctorT>::value == true && vec_size % kStride == 0,
                                   AlignVec<OUT, vec_size>>::type
ApplyVec(const FunctorT &functor, const IN... in[vec_size]) {
  AlignVec<OUT, vec_size> ret;

#pragma unroll
  for (uint j = 0; j < vec_size; j += kStride) {
    functor.Apply2(ret.elements_ + j, (in + j)...);
  }
  return ret;
}

template <uint vec_size, typename FunctorT, typename OUT, typename... IN>
__device__ typename std::enable_if<CheckApply2<FunctorT>::value == false || vec_size % kStride != 0,
                                   AlignVec<OUT, vec_size>>::type
ApplyVec(const FunctorT &functor, const IN... in[vec_size]) {
  AlignVec<OUT, vec_size> ret;
#pragma unroll
  for (uint j = 0; j < vec_size; ++j) {
    ret.elements_[j] = functor((in[j])...);
  }
  return ret;
}

template <uint vec_size, bool tail, typename FactoryT, typename OUT, typename... IN>
__global__ void __launch_bounds__(kThreadsPerBlock)
  DoApply(FactoryT factory, uint vec_nums, AlignVec<OUT, vec_size> *vec_out, const AlignVec<IN, vec_size> *...vec_in,
          uint tail_nums, OUT *tail_out, const IN *...tail_in) {
  auto functor = factory();
  const uint global_tid = blockIdx.x * kThreadsPerBlock + threadIdx.x;
  for (uint i = global_tid; i < vec_nums; i += blockDim.x * gridDim.x) {
    vec_out[i] = ApplyVec<vec_size, decltype(functor), OUT, IN...>(functor, (vec_in[i].elements_)...);
  }
  if (tail && global_tid < tail_nums) {
    tail_out[global_tid] = functor((tail_in[global_tid])...);
  }
}

template <uint vec_size, typename FactoryT, typename OUT, typename... IN>
cudaError_t LaunchKernel(FactoryT factory, uint nums, OUT *out, const IN *...in, cudaStream_t stream) {
  const uint vec_nums = nums / vec_size;
  const uint tail_offset = vec_nums * vec_size;
  const uint tail_nums = nums - tail_offset;
  CudaConfig config;
  cudaError_t err = GetCurrentConfig(&config);
  if (err != cudaSuccess) {
    return err;
  }
  uint num_blocks = GetBestBlocks(vec_nums, config);
  auto func =
    tail_nums > 0 ? DoApply<vec_size, true, FactoryT, OUT, IN...> : DoApply<vec_size, false, FactoryT, OUT, IN...>;
  dim3 block{kThreadsPerBlock};
  dim3 grid{uint(num_blocks)};
  func<<<grid, block, 0, stream>>>(factory, vec_nums, reinterpret_cast<AlignVec<OUT, vec_size> *>(out),
                                   (reinterpret_cast<const AlignVec<IN, vec_size> *>(in))..., tail_nums,
                                   out + tail_offset, (in + tail_offset)...);
  return cudaPeekAtLastError();
}

template <typename FactoryT, typename OUT, typename... IN>
struct DoLaunch {
  static cudaError_t Launch(FactoryT factory, uint n, OUT *out, const IN *...in, cudaStream_t stream) {
    constexpr uint max_pack_size = VecSize<OUT, IN...>();
    if (IsAligned<max_pack_size, OUT, IN...>(out, in...)) {
      return LaunchKernel<max_pack_size, FactoryT, OUT, IN...>(factory, n, out, in..., stream);
    }
    return LaunchKernel<1, FactoryT, OUT, IN...>(factory, n, out, in..., stream);
  }
};

template <typename FunctorT>
struct TransitFactory {
  explicit TransitFactory(FunctorT functor) : transit_impl_(functor) {}
  __device__ FunctorT operator()() const { return transit_impl_; }

 private:
  FunctorT transit_impl_;
};

// API elementwise for input: a, output: out.
template <typename FactoryT, typename OUT, typename A>
inline cudaError_t UnaryTransit(FactoryT factory, uint n, OUT *out, const A *a, cudaStream_t stream) {
  return DoLaunch<FactoryT, OUT, A>::Launch(factory, n, out, a, stream);
}

template <typename FunctorT, typename OUT, typename A>
inline cudaError_t Unary(FunctorT functor, uint n, OUT *out, const A *a, cudaStream_t stream) {
  return UnaryTransit(TransitFactory<FunctorT>(functor), n, out, a, stream);
}

template <typename FactoryT, typename OUT, typename A, typename B>
inline cudaError_t BinaryTransit(FactoryT factory, uint n, OUT *out, const A *a, const B *b, cudaStream_t stream) {
  return DoLaunch<FactoryT, OUT, A, B>::Launch(factory, n, out, a, b, stream);
}

// API elementwise for input: [a, b], output: out.
template <typename FunctorT, typename OUT, typename A, typename B>
inline cudaError_t Binary(FunctorT functor, uint n, OUT *out, const A *a, const B *b, cudaStream_t stream) {
  return BinaryTransit(TransitFactory<FunctorT>(functor), n, out, a, b, stream);
}

template <typename FactoryT, typename OUT, typename A, typename B, typename C>
inline cudaError_t TernaryTransit(FactoryT factory, uint n, OUT *out, const A *a, const B *b, const C *c,
                                  cudaStream_t stream) {
  return DoLaunch<FactoryT, OUT, A, B, C>::Launch(factory, n, out, a, b, c, stream);
}

// API elementwise for input: [a, b, c], output: out.
template <typename FunctorT, typename OUT, typename A, typename B, typename C>
inline cudaError_t Ternary(FunctorT functor, uint n, OUT *out, const A *a, const B *b, const C *c,
                           cudaStream_t stream) {
  return TernaryTransit(TransitFactory<FunctorT>(functor), n, out, a, b, c, stream);
}
}  // namespace elementwise
}  // namespace cuda
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_UTILS_IMPL_CUH_
