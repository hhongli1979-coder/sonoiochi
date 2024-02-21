/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/aicpu/aicpu_ops/fused_overflow_kernel.h"
#include <string>
#include <thread>
#include <complex>
#include "proto/aicpu_tensor.pb.h"
#include "common/atomic_op.h"
#include "utils/eigen_tensor.h"
#include "aicpu_sharder/aicpu_sharder.h"

namespace aicpu {
namespace {
template <typename T>
inline bool IsInFinite(const T x) {
  return !std::isfinite(x);
}
template <>
inline bool IsInFinite(const Eigen::half x) {
  return !Eigen::half_impl::isfinite(x);
}
}  // namespace
constexpr auto kFusedOverflowInputNum = 1;
constexpr auto kFusedOverflowOutputNum = 1;
constexpr auto kDim0 = 0;
constexpr auto kDim1 = 1;

uint32_t FusedOverflowKernel::ParseKernelParam() {
  if (node_def_.inputs_size() != kFusedOverflowInputNum) {
    AICPU_LOGE("For 'FusedOverflow', input number must be 1, but got %d", node_def_.inputs_size());
    return kAicpuKernelStateInvalid;
  }

  if (node_def_.outputs_size() != kFusedOverflowOutputNum) {
    AICPU_LOGE("For 'FusedOverflow', output number must be 1, but got %d", node_def_.outputs_size());
    return kAicpuKernelStateInvalid;
  }
  aicpuops::Tensor input_tensor = node_def_.inputs(0);
  input_data_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  input_data_size_ = GetTensorMemSizeByShape(node_def_.inputs(kDim0));
  output_data_size_ = GetTensorMemSizeByShape(node_def_.outputs(kDim0));
  return kAicpuKernelStateSucess;
}

template <typename T>
uint32_t FusedOverflowKernel::FusedOverflowTask() {
  const auto inputs_addr = reinterpret_cast<T *>(io_addrs_[kDim0]);
  auto output_addr = reinterpret_cast<int64_t *>(io_addrs_[kDim1]);
  auto element_size = input_data_size_ / sizeof(T);
  // atomic overflow flag: 1 for overflow, 0 for normal number. default 0;
  std::atomic<int64_t> overflow_flag(0);
  auto check_overflow = [this, &inputs_addr, &overflow_flag](size_t start, size_t end) {
    for (size_t id = start; id < end; id++) {
      if (IsInFinite(inputs_addr[id])) {
        overflow_flag.store(1);
        return;
      }
    }
  };
  const int64_t per_unit_size =
    static_cast<int64_t>(element_size) / static_cast<int64_t>(std::thread::hardware_concurrency());
  ParallelFor(static_cast<int64_t>(element_size), per_unit_size, check_overflow);
  output_addr[0] = overflow_flag.load();
  return kAicpuKernelStateSucess;
}

uint32_t FusedOverflowKernel::DoCompute() {
  switch (input_data_type_) {
    case aicpuops::DataType::MS_INT32:
      return FusedOverflowTask<int>();
    case aicpuops::DataType::MS_INT64:
      return FusedOverflowTask<int64_t>();
    case aicpuops::DataType::MS_FLOAT32:
      return FusedOverflowTask<float>();
    case aicpuops::DataType::MS_FLOAT64:
      return FusedOverflowTask<double>();
    case aicpuops::DataType::MS_UINT32:
      return FusedOverflowTask<uint32_t>();
    case aicpuops::DataType::MS_UINT64:
      return FusedOverflowTask<uint64_t>();
    case aicpuops::DataType::MS_FLOAT16:
      return FusedOverflowTask<Eigen::half>();
    default:
      AICPU_LOGE("FusedOverflow kernel data type [%s] not support.", static_cast<int>(input_data_type_));
      return kAicpuKernelStateInvalid;
  }
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t FusedOverflow(void *param) {
  aicpu::FusedOverflowKernel fused_overflow_kernel;
  return fused_overflow_kernel.Compute(param);
}
}
