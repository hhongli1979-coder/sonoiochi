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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FLOOR_DIV_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FLOOR_DIV_CPU_KERNEL_H_

#include <vector>

#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
namespace mindspore {
namespace kernel {
class FloorDivCPUKernel : public CPUKernel {
 public:
  FloorDivCPUKernel() = default;
  ~FloorDivCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs,
              const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:

  template <typename T>
  void SpecialLaunch(int64_t start, int64_t end, const T *input1, const T *input2, T *output);

//  template <typename T>
//  void NoBcastLaunch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
//
//  template <typename T>
//  void BcastLaunch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs, Bcast &bcast);

 private:
  std::map<TypeId, size_t> dtype_map_ = {
    {kNumberTypeFloat16, sizeof(float16)}, {kNumberTypeFloat32, sizeof(float)}, {kNumberTypeFloat64, sizeof(double)},
    {kNumberTypeInt8, sizeof(int8_t)}, {kNumberTypeInt16, sizeof(int16_t)}, {kNumberTypeInt32, sizeof(int32_t)},
    {kNumberTypeInt64, sizeof(int64_t)}, {kNumberTypeUInt8, sizeof(uint8_t)}, {kNumberTypeUInt16, sizeof(uint16_t)},
  };

  TypeId input_dtype_{kTypeUnknown};

};

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8), FloorDivCPUKernel);

MS_REG_CPU_KERNEL(FloorDiv, KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16), FloorDivCPUKernel);

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FLOOR_DIV_CPU_KERNEL_H_
