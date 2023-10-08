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

#include "plugin/device/cpu/kernel/fill_v2_cpu_kernel.h"
#include <cmath>
#include <string>
#include <thread>
#include <map>
#include <complex>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
bool FillV2CpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

template <typename T>
bool FillV2CpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                      const std::vector<kernel::KernelTensor *> &,
                                      const std::vector<kernel::KernelTensor *> &outputs) {
  const auto output = outputs[kIndex0];
  auto *output_data = static_cast<T *>(output->device_ptr());
  auto *value_data = static_cast<T *>(inputs[kIndex1]->device_ptr());
  size_t lens = static_cast<size_t>(output->size() / sizeof(T));
  auto task = [output_data, value_data](const size_t start, const size_t end) {
    for (size_t i = start; i < end; i++) {
      output_data[i] = *value_data;
    }
  };
  ParallelLaunchAutoSearch(task, lens, this, &parallel_search_info_);
  return true;
}

#define FILL_V2_CPU_REG(MS_T, T)                      \
  KernelAttr()                                        \
    .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64) \
    .AddInputAttr(kObjectTypeNumber, MS_T)            \
    .AddOutputAttr(MS_T),                             \
    &FillV2CpuKernelMod::LaunchKernel<T>

std::vector<std::pair<KernelAttr, FillV2CpuKernelMod::FillV2LaunchFunc>> FillV2CpuKernelMod::func_list_ = {
  {FILL_V2_CPU_REG(kNumberTypeBool, bool)},
  {FILL_V2_CPU_REG(kNumberTypeInt8, int8_t)},
  {FILL_V2_CPU_REG(kNumberTypeInt16, int16_t)},
  {FILL_V2_CPU_REG(kNumberTypeInt64, int64_t)},
  {FILL_V2_CPU_REG(kNumberTypeUInt8, uint8_t)},
  {FILL_V2_CPU_REG(kNumberTypeUInt16, uint16_t)},
  {FILL_V2_CPU_REG(kNumberTypeUInt32, uint32_t)},
  {FILL_V2_CPU_REG(kNumberTypeUInt64, uint64_t)},
  {FILL_V2_CPU_REG(kNumberTypeFloat16, float16)},
  {FILL_V2_CPU_REG(kNumberTypeFloat32, float)},
  {FILL_V2_CPU_REG(kNumberTypeFloat64, double)},
  {FILL_V2_CPU_REG(kNumberTypeComplex64, std::complex<float>)},
  {FILL_V2_CPU_REG(kNumberTypeComplex128, std::complex<double>)}};

std::vector<KernelAttr> FillV2CpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, FillV2CpuKernelMod::FillV2LaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, FillV2, FillV2CpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
