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
 * once_compute_thread_sizetributed under the License is
 * once_compute_thread_sizetributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
 * CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

#include "backend/kernel_compiler/cpu/sparse_segment_sum_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
void SparseSegmentSumCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  MS_EXCEPTION_IF_NULL(kernel_node);
  constexpr int kzero = 0;
  constexpr int ktwo = 2;
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kzero);
  segment_shape = AnfAlgo::GetInputDeviceShape(kernel_node, ktwo);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kzero);
}

bool SparseSegmentSumCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  switch (x_dtype) {
    case (kNumberTypeInt8):
      LaunchKernel<int8_t>(inputs, outputs);
      break;
    case (kNumberTypeInt16):
      LaunchKernel<int16_t>(inputs, outputs);
      break;
    case (kNumberTypeInt32):
      LaunchKernel<int32_t>(inputs, outputs);
      break;
    case (kNumberTypeInt64):
      LaunchKernel<int64_t>(inputs, outputs);
      break;
    case (kNumberTypeUInt8):
      LaunchKernel<uint8_t>(inputs, outputs);
      break;
    case (kNumberTypeUInt16):
      LaunchKernel<uint16_t>(inputs, outputs);
      break;
    case (kNumberTypeFloat16):
      LaunchKernel<float16>(inputs, outputs);
      break;
    case (kNumberTypeFloat32):
      LaunchKernel<float>(inputs, outputs);
      break;
    case (kNumberTypeFloat64):
      LaunchKernel<double>(inputs, outputs);
      break;
    default:
      MS_EXCEPTION(TypeError) << "For '" << kernel_name_ << "', data type of x is " << TypeIdLabel(x_dtype)
                              << " which is not supported.";
  }
  return true;
}

template <typename T>
void SparseSegmentSumCPUKernel::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &outputs) {
  size_t n = std::accumulate(x_shape.begin(), x_shape.end(), 1, std::multiplies<int>()) / x_shape[0];
  size_t m = std::accumulate(segment_shape.begin(), segment_shape.end(), 1, std::multiplies<int>());
  auto x_shape0 = static_cast<int32_t>(x_shape[0]);
  auto dataptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto indicesptr = reinterpret_cast<int32_t *>(inputs[1]->addr);
  auto segment_idsptr = reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto yptr = reinterpret_cast<T *>(outputs[0]->addr);
  if (segment_idsptr[0] != 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input segment_ids can't miss ids.";
  }
  for (size_t i = 1; i < m; i++) {
    if (segment_idsptr[i] < segment_idsptr[i - 1]) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input segment_ids should be sorted.";
    }
    if (segment_idsptr[i] - segment_idsptr[i - 1] > 1) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input segment_ids can't miss ids.";
    }
  }
  for (size_t i = 0; i < m; i++) {
    if (indicesptr[i] >= x_shape0) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input indices out of range.";
    }
  }
  int oldindex = -1;
  for (size_t i = 0; i < m; i++) {
    if (oldindex != segment_idsptr[i]) {
      oldindex = segment_idsptr[i];
      for (size_t j = 0; j < n; j++) {
        yptr[j + oldindex * n] = (T)0;
      }
    }
    for (size_t j = 0; j < n; j++) {
      yptr[j + oldindex * n] += dataptr[j + indicesptr[i] * n];
    }
  }
}

void SparseSegmentSumCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  auto input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  constexpr int kone = 1;
  constexpr int kthree = 3;
  if (input_num != kthree) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but SparseSegmentSumCPUKernel needs 3 inputs.";
  }
  auto output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kone) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but SparseSegmentSumCPUKernel needs 1 output.";
  }
}
}  // namespace kernel
}  // namespace mindspore
