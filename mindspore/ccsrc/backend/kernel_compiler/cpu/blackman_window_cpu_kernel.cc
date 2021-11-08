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
#include <math.h>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kBlackmanWindowInputsNum = 1;
constexpr size_t kBlackmanWindowOutputsNum = 1;
}  // namespace

template <typename T, typename S>
void BlackmanWindowCPUKernel<T,S>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_dtype = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  periodic_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "periodic");
  if ((input_dtype != kNumberTypeInt32) && (input_dtype != kNumberTypeInt64)) {
    MS_LOG(EXCEPTION) << "Input tensor types must be int32 or int64.";
  }
  input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (input_shape.size() > 0) {
    MS_LOG(EXCEPTION) << "The dim of input should not be more than 0.";
  }
}

template <typename T, typename S>
bool BlackmanWindowCPUKernel<T,S>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kBlackmanWindowInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kBlackmanWindowOutputsNum, kernel_name_);
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<S *>(outputs[0]->addr);
  size_t window_length = *input;
  double pre_window_length = window_length;
  if (*input < 0) {
    MS_LOG(EXCEPTION) << "Input window_length must ≥ 0!";
  }
  if (*input == 0) {
    *output = static_cast<S>(0.);
    return true;
  }
  if (*input == 1) {
    *output = static_cast<S>(1.);
    return true;
  }
  if (periodic_) {
    window_length += 1;
  }
  const double x = static_cast<double>(window_length); 
  for (size_t i = 0; i < pre_window_length; i++) {
    auto temp = static_cast<S>(0.08 * cos((4 * M_PI * i) / (x - 1)) - 0.5 * cos((2 * M_PI * i) / (x - 1)) + 0.42);
    *(output + i) = temp;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore