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

#include "backend/kernel_compiler/cpu/blackman_window_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
void BlackmanWindowCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_dtype = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  periodic_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "periodic");
  if ((input_dtype != kNumberTypeInt32) && (input_dtype != kNumberTypeInt64)) {
    MS_LOG(EXCEPTION) << "Input tensor types must be int32 or int64";
  }
  input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (input_shape.size() > 0) {
    MS_LOG(EXCEPTION) << "The dim of input should not be more than 0";
  }
}

void BlackmanWindowCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 1) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but BlackmanWindowCPUKernel needs 1 input.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but BlackmanWindowCPUKernel needs 1 output.";
  }
}

template <typename T, typename S>
void BlackmanWindowCPUKernel::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &outputs) {
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<S *>(outputs[0]->addr);
  const int window_length = *input;
  if (*input < 0) {
    MS_LOG(EXCEPTION) << "Input window_length must ≥ 0!";
  }
  if (*input == 1) {
    *output = static_cast<S>(1.);
  } else {
    if (periodic_) {
      *input += 1;
    }
    const int64_t first_half_size = static_cast<int64_t>((*input - 1) / 2);
    const double x = static_cast<double>(*input);
    for (int i = 0; i <= first_half_size; i++) {
      auto value = static_cast<S>((2. * i) / (x - 1.));
      *(output + i) = value;
    }
    for (int i = first_half_size + 1; i < window_length; i++) {
      auto value = static_cast<S>(2. - (2. * i) / (x - 1.));
      *(output + i) = value;
    }
  }
}

bool BlackmanWindowCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  if (output_dtype == kNumberTypeFloat16) {
    if (input_dtype == kNumberTypeInt32) {
      LaunchKernel<int32_t, float16>(inputs, outputs);
    } else if (input_dtype == kNumberTypeInt64) {
      LaunchKernel<int64_t, float16>(inputs, outputs);
    }
  } else if (output_dtype == kNumberTypeFloat32) {
    if (input_dtype == kNumberTypeInt32) {
      LaunchKernel<int32_t, float>(inputs, outputs);
    } else if (input_dtype == kNumberTypeInt64) {
      LaunchKernel<int64_t, float>(inputs, outputs);
    }
  } else if (output_dtype == kNumberTypeFloat64) {
    if (input_dtype == kNumberTypeInt32) {
      LaunchKernel<int32_t, double>(inputs, outputs);
    } else if (input_dtype == kNumberTypeInt64) {
      LaunchKernel<int64_t, double>(inputs, outputs);
    }
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore
