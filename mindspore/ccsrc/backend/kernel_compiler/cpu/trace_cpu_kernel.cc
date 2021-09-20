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
#include <algorithm>
#include "backend/kernel_compiler/cpu/trace_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {

template <typename T>
void TraceCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  size_t input_dim = input_shape_.size();
  if (input_dim != kInputDim) {
    MS_LOG(EXCEPTION) << "Input tensor dim is " << input_dim << ", but TraceCPUKernel needs " << kInputDim
                      << " dim of input.";
  }
}

template <typename T>
bool TraceCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                               const std::vector<kernel::AddressPtr> &outputs) {
  auto x = reinterpret_cast<T *>(inputs[0]->addr);
  auto y = reinterpret_cast<T *>(outputs[0]->addr);
  size_t min_size = std::min(input_shape_[0], input_shape_[1]);
  (void)memset_s(y, outputs[0]->size, 0, outputs[0]->size);
  for (size_t i = 0; i < min_size; ++i) {
    *y += *(x + i * input_shape_[1] + i);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
