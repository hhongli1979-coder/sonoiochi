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

#include <cmath>
#include "backend/kernel_compiler/cpu/blackman_window_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kBlackmanWindowInputsNum = 1;
constexpr size_t kBlackmanWindowOutputsNum = 1;
}  // namespace

template <typename T, typename S>
void BlackmanWindowCPUKernel<T, S>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_dtype = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  periodic_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "periodic");
  if ((input_dtype != kNumberTypeInt32) && (input_dtype != kNumberTypeInt64)) {
    MS_LOG(EXCEPTION) << "The type of window_length must be int32 or int64.";
  }
  input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (input_shape.size() > 0) {
    MS_EXCEPTION(ValueError) << "The dim of window_length must be 0.";
  }
  node_wpt_ = kernel_node;
}

template <typename T, typename S>
bool BlackmanWindowCPUKernel<T, S>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }

  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kBlackmanWindowInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kBlackmanWindowOutputsNum, kernel_name_);
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto output = reinterpret_cast<S *>(outputs[0]->addr);

  if (*input < 0) {
    MS_EXCEPTION(ValueError) << "Input window_length must >= 0!";
  }

  size_t window_length = static_cast<size_t>(*input);
  double pre_window_length = static_cast<double>(window_length);
  const size_t OUTPUTISONE = 1.0;

  std::vector<size_t> out_shape = {window_length};
  std::vector<TypeId> dtypes = {AnfAlgo::GetOutputDeviceDataType(node_, 0)};

  if (*input == 1) {
    *output = static_cast<S>(OUTPUTISONE);
  } else {
    if (periodic_) {
      window_length += 1;
    }
    const double PI = 3.14159265358979323846;
    const double x = static_cast<double>(window_length);
    for (size_t i = 0; i < pre_window_length; i++) {
      auto temp = static_cast<S>(0.08 * cos((4 * PI * i) / (x - 1)) - 0.5 * cos((2 * PI * i) / (x - 1)) + 0.42);
      *(output + i) = temp;
    }
  }

  AnfAlgo::SetOutputInferTypeAndShape(dtypes, {out_shape}, node_.get());
  return true;
}
}  // namespace kernel
}  // namespace mindspore
