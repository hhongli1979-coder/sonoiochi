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

#include "kernel/cpu/empty_cpu_kernel.h"
#include <algorithm>
#include "common/ms_factory.h"

namespace mindspore {
namespace kernel {
namespace empty_cpu {
namespace {
constexpr size_t kEmptyInputsNum = 3;
constexpr size_t kEmptyOutputsNum = 1;
}  // namespace

bool EmptyCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmptyInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmptyOutputsNum, kernel_name_);

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[pair.second].second;
  return true;
}

template<typename T>
bool EmptyCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &,
                                         const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmptyInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmptyOutputsNum, kernel_name_);
  auto device_name_opt = inputs[kIndex2]->GetOptionalValueWithCheck<int64_t>();
  if (device_name_opt.has_value()) {
    auto device_name_enum = device_name_opt.value();
    if (device_name_enum != DEVICE_ASCEND && device_name_enum != DEVICE_NPU) {
      MS_LOG(EXCEPTION) << "Empty kbk mode support ['Ascend', 'npu'] for device";
    }
  }
  return true;
}

// In Kernel, the type of mstype is kNumberTypeInt64;
#define EMPTY_CPU_REG(MS_I, MS_O, T)                      \
  KernelAttr()                                            \
    .AddInputAttr(kObjectTypeTuple, MS_I)                 \
    .AddOptionalInputAttr(kNumberTypeInt64)               \
    .AddOptionalInputAttr(kNumberTypeInt64)               \
    .AddOutputAttr(MS_O),                                 \
    &EmptyCpuKernelMod::LaunchKernel<T>

std::vector<std::pair<KernelAttr, EmptyCpuKernelMod::EmptyFunc>> EmptyCpuKernelMod::func_list_ = {
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeFloat16, float16)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeFloat32, float)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeFloat64, double)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt8, int8_t)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt16, int16_t)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, int32_t)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, int64_t)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeUInt8, uint8_t)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeBool, bool)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeComplex64, complex64)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeComplex128, complex128)},
  {EMPTY_CPU_REG(kNumberTypeInt32, kNumberTypeBFloat16, bfloat16)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeFloat16, float16)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeFloat32, float)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeFloat64, double)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt8, int8_t)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt16, int16_t)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, int32_t)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, int64_t)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeUInt8, uint8_t)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeBool, bool)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeComplex64, complex64)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeComplex128, complex128)},
  {EMPTY_CPU_REG(kNumberTypeInt64, kNumberTypeBFloat16, bfloat16)}};

std::vector<KernelAttr> EmptyCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, EmptyFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Empty, EmptyCpuKernelMod);
}  // namespace empty_cpu
}  // namespace kernel
}  // namespace mindspore
