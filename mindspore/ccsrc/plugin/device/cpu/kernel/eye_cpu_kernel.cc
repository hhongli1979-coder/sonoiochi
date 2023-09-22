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

#include "plugin/device/cpu/kernel/eye_cpu_kernel.h"
#include <algorithm>
#include <memory>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
template <typename T>
bool EyeCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &,
                                   const std::vector<kernel::KernelTensor *> &outputs) {
  auto num_n = static_cast<int64_t *>(inputs[kIndex0]->device_ptr())[0];
  auto num_m = static_cast<int64_t *>(inputs[kIndex1]->device_ptr())[0];
  int64_t num_min = (num_n > num_m) ? num_m : num_n;

  auto ouput_ptr = outputs[0]->device_ptr();
  size_t data_size = outputs[0]->size();
  auto ret = memset_s(ouput_ptr, data_size, 0, data_size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memset_s failed, ret=" << ret;
  }

  auto *output_addr = reinterpret_cast<T *>(outputs[0]->device_ptr());
  T num = static_cast<T>(1);
  for (int64_t i = 0; i < num_min; i++) {
    *(output_addr + (num_m_ + 1) * i) = static_cast<T>(num);
  }
  return true;
}

#define EYE_CPU_REG(MS_T, T)                           \
  KernelAttr()                                         \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) \
    .AddOutputAttr(MS_T),                              \
    &EyeCpuKernelMod::LaunchKernel<T>

const std::vector<std::pair<KernelAttr, EyeCpuKernelMod::KernelRunFunc>> &EyeCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, EyeCpuKernelMod::KernelRunFunc>> func_list = {
    {EYE_CPU_REG(kNumberTypeFloat16, float16)},
    {EYE_CPU_REG(kNumberTypeFloat32, float)},
    {EYE_CPU_REG(kNumberTypeFloat64, double)},
    {EYE_CPU_REG(kNumberTypeInt8, int8_t)},
    {EYE_CPU_REG(kNumberTypeInt16, int16_t)},
    {EYE_CPU_REG(kNumberTypeInt32, int32_t)},
    {EYE_CPU_REG(kNumberTypeInt64, int64_t)},
    {EYE_CPU_REG(kNumberTypeUInt8, uint8_t)},
    {EYE_CPU_REG(kNumberTypeUInt16, uint16_t)},
    {EYE_CPU_REG(kNumberTypeUInt32, uint32_t)},
    {EYE_CPU_REG(kNumberTypeUInt64, uint64_t)},
    {EYE_CPU_REG(kNumberTypeComplex64, std::complex<float>)},
    {EYE_CPU_REG(kNumberTypeComplex128, std::complex<double>)},
    {EYE_CPU_REG(kNumberTypeBool, bool)}};
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Eye, EyeCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
