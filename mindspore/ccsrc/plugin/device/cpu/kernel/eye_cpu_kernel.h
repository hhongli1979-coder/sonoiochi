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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EYE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EYE_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include <algorithm>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class EyeCpuKernelMod : public NativeCpuKernelMod {
 public:
  EyeCpuKernelMod() = default;
  ~EyeCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs) override;

 private:
  size_t num_rows{0};
  int64_t num_n_;
  int64_t num_m_;
};

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeFloat32), EyeCpuKernelMod, float);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeInt8), EyeCpuKernelMod, int8_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeInt16), EyeCpuKernelMod, int16_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeInt32), EyeCpuKernelMod, int32_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeInt64), EyeCpuKernelMod, int64_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeUInt8), EyeCpuKernelMod, uint8_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeUInt16), EyeCpuKernelMod, uint16_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeUInt32), EyeCpuKernelMod, uint32_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeUInt64), EyeCpuKernelMod, uint64_t);

MS_REG_CPU_KERNEL_T(Eye, KernelAttr().AddOutputAttr(kNumberTypeFloat16), EyeCpuKernelMod, float16);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_LOGSPACE_CPU_KERNEL_H_
