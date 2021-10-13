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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVEAVGPOOL3DGRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVEAVGPOOL3DGRAD_CPU_KERNEL_H_
#include <functional>
#include <memory>
#include <vector>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename SCALAR_T>
class AdaptiveAvgPool3dGradCPUKernel : public CPUKernel {
 public:
  AdaptiveAvgPool3dGradCPUKernel() = default;
  ~AdaptiveAvgPool3dGradCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> grad_output_dim_sizes;
  std::vector<size_t> orig_input_shape_dim_sizes;
  std::vector<size_t> grad_input_dim_sizes;
};

MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
  AdaptiveAvgPool3dGradCPUKernel, uint8_t);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
  AdaptiveAvgPool3dGradCPUKernel, int8_t);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
  AdaptiveAvgPool3dGradCPUKernel, int16_t);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  AdaptiveAvgPool3dGradCPUKernel, int32_t);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  AdaptiveAvgPool3dGradCPUKernel, int64_t);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
  AdaptiveAvgPool3dGradCPUKernel, float16);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
  AdaptiveAvgPool3dGradCPUKernel, float);
MS_REG_CPU_KERNEL_T(
  AdaptiveAvgPool3dGrad,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
  AdaptiveAvgPool3dGradCPUKernel, double);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVEAVGPOOL3DGRAD_CPU_KERNEL_H_
