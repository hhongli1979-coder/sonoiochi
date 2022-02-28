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

#include <string>
#include "plugin/device/cpu/kernel/eye_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kEyeInputsNum = 3;
constexpr size_t kEyeOutputsNum = 1;
}  // namespace

template <typename T>
void EyeCpuKernelMod<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  num_n_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_rows");
  num_m_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_columns");
  if (num_n_ < 1) {
    MS_EXCEPTION(ValueError) << "For Eye, n is " << num_n_ << ", but n should be greater than 0.";
  }
  if (num_m_ < 1) {
    MS_EXCEPTION(ValueError) << "For Eye, m is " << num_m_ << ", but m should be greater than 0.";
  }
}

template <typename T>
bool EyeCpuKernelMod<T>::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                                const std::vector<kernel::AddressPtr> &outputs) {
  int64_t num_min = (num_n_ > num_m_) ? num_m_ : num_n_;
  auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  size_t data_num = outputs[0]->size;
  int64_t data_size = data_num * sizeof(T);
  memset(output_addr, 0.0, data_size);
  T num = static_cast<T>(1);
  for (int64_t i = 0; i < num_min; i++) {
    *(output_addr + (num_m_ + 1) * i) = static_cast<T>(num);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
