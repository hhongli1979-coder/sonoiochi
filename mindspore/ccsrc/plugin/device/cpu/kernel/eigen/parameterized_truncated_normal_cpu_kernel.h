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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PARAMETERIZED_TRUNCATED_NORMAL_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PARAMETERIZED_TRUNCATED_NORMAL_CPU_KERNEL_H_

#include <vector>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"
namespace mindspore {
namespace kernel {
template <typename T>
class ParameterizedTruncatedNormalCPUKernelMod : public NativeCpuKernelMod {
 public:
  ParameterizedTruncatedNormalCPUKernel() = default;
  ~ParameterizedTruncatedNormalCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs,
              const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> mean_shape_;
  std::vector<size_t> stdevs_shape_;
  std::vector<size_t> max_shape_;
  std::vector<size_t> min_shape_;
  std::vector<size_t> output_shape_;
};

MS_REG_CPU_KERNEL_T(ParameterizedTruncatedNormal,
                    KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kNumberTypeFloat16),
                        .AddInputAttr(kNumberTypeFloat16),
                        .AddOutputAttr(kNumberTypeFloat16),
                    ParameterizedTruncatedNormalCPUKernel, float16);

MS_REG_CPU_KERNEL_T(ParameterizedTruncatedNormal,
                    KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kNumberTypeFloat32),
                        .AddInputAttr(kNumberTypeFloat32),
                        .AddOutputAttr(kNumberTypeFloat32),
                    ParameterizedTruncatedNormalCPUKernel, float);

MS_REG_CPU_KERNEL_T(ParameterizedTruncatedNormal,
                    KernelAttr()
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kNumberTypeFloat64),
                        .AddInputAttr(kNumberTypeFloat64),
                        .AddOutputAttr(kNumberTypeFloat64),
                    ParameterizedTruncatedNormalCPUKernel,double);

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PARAMETERIZED_TRUNCATED_NORMAL_CPU_KERNEL_H_
