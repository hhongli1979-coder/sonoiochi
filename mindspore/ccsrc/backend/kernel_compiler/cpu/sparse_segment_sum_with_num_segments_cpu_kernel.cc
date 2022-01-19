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

#include "backend/kernel_compiler/cpu/sparse_segment_sum_with_num_segments_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
void SparseSegmentSumWithNumSegmentsCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  CheckParam(kernel_node);
  MS_EXCEPTION_IF_NULL(kernel_node);
  constexpr int kzero = 0;
  constexpr int kone = 1;
  constexpr int ktwo = 2;
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kzero);
  indices_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kone);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kzero);
  segment_ids_shape = AnfAlgo::GetInputDeviceShape(kernel_node, ktwo);
  y_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, kzero);
}

bool SparseSegmentSumWithNumSegmentsCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                      const std::vector<kernel::AddressPtr> &,
                                                      const std::vector<kernel::AddressPtr> &outputs) {
  switch (x_dtype) {
    case (kNumberTypeInt8):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<int8_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<int8_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeInt16):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<int16_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<int16_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeInt32):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<int32_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<int32_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeInt64):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<int64_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<int64_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeUInt8):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<uint8_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<uint8_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeUInt16):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<uint16_t, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<uint16_t, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeFloat16):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<float16, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<float16, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeFloat32):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<float, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<float, int64_t>(inputs, outputs);
        break;
      }
    case (kNumberTypeFloat64):
      if (indices_dtype == kNumberTypeInt32) {
        LaunchKernel<double, int32_t>(inputs, outputs);
        break;
      } else {
        LaunchKernel<double, int64_t>(inputs, outputs);
        break;
      }
    default:
      MS_EXCEPTION(TypeError) << "For '" << kernel_name_ << "', data type of x is " << TypeIdLabel(x_dtype)
                              << " which is not supported.";
  }
  return true;
}

template <typename T1, typename T2>
void SparseSegmentSumWithNumSegmentsCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                            const std::vector<kernel::AddressPtr> &outputs) {
  size_t n = std::accumulate(x_shape.begin(), x_shape.end(), 1, std::multiplies<int>()) / x_shape[0];
  size_t m = std::accumulate(segment_ids_shape.begin(), segment_ids_shape.end(), 1, std::multiplies<int>());
  size_t num_elements = std::accumulate(y_shape.begin(), y_shape.end(), 1, std::multiplies<int>());
  auto x_shape0 = static_cast<T2>(x_shape[0]);
  auto x_addr = reinterpret_cast<T1 *>(inputs[0]->addr);
  auto indices_addr = reinterpret_cast<T2 *>(inputs[1]->addr);
  auto segment_ids_addr = reinterpret_cast<T2 *>(inputs[2]->addr);
  auto num_segments_addr = reinterpret_cast<T2 *>(inputs[3]->addr);
  auto y_addr = reinterpret_cast<T1 *>(outputs[0]->addr);
  for (size_t i = 1; i < m; i++) {
    if (segment_ids_addr[i] < segment_ids_addr[i - 1]) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input segment_ids should be sorted.";
    }
  }
  if (segment_ids_addr[m - 1] >= num_segments_addr[0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', num_segments must bigger than the last number of segment_ids.";
  }
  for (size_t i = 0; i < m; i++) {
    if (indices_addr[i] >= x_shape0) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input indices out of range.";
    }
  }
  for (size_t i = 0; i < num_elements; i++) {
    y_addr[i] = (T1)0;
  }
  int oldindex = -1;
  for (size_t i = 0; i < m; i++) {
    if (oldindex != segment_ids_addr[i]) {
      oldindex = segment_ids_addr[i];
      for (size_t j = 0; j < n; j++) {
        y_addr[j + oldindex * n] = (T1)0;
      }
    }
    for (size_t j = 0; j < n; j++) {
      y_addr[j + oldindex * n] += x_addr[j + indices_addr[i] * n];
    }
  }
}

void SparseSegmentSumWithNumSegmentsCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  auto input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  constexpr int kone = 1;
  constexpr int kfour = 4;
  if (input_num != kfour) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num
                      << ", but SparseSegmentSumWithNumSegmentsCPUKernel needs 4 inputs.";
  }
  auto output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kone) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num
                      << ", but SparseSegmentSumWithNumSegmentsCPUKernel needs 1 output.";
  }
}
}  // namespace kernel
}  // namespace mindspore
