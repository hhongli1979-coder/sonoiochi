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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_BCAST_GRAD_ARGS_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_BCAST_GRAD_ARGS_CPU_KERNEL_H_
#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class BroadcastGradientArgsCPUKernel : public CPUKernel {
 public:
  BroadcastGradientArgsCPUKernel() = default;
  ~BroadcastGradientArgsCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  void CheckParam(const CNodePtr &kernel_node);
  int64_t s0_num_ = 0;
  int64_t s1_num_ = 0;
};

MS_REG_CPU_KERNEL_T(BroadcastGradientArgs,
                    KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32)
                      .AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
                    BroadcastGradientArgsCPUKernel, int32_t);
MS_REG_CPU_KERNEL_T(BroadcastGradientArgs,
                    KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64)
                      .AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
                    BroadcastGradientArgsCPUKernel, int64_t);
MS_REG_CPU_KERNEL_T(BroadcastGradientArgs,
                    KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64)
                      .AddOutputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
                    BroadcastGradientArgsCPUKernel, uint64_t);
MS_REG_CPU_KERNEL_T(BroadcastGradientArgs,
                    KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32)
                      .AddOutputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
                    BroadcastGradientArgsCPUKernel, uint32_t);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_BCAST_GRAD_ARGS_CPU_KERNEL_H_
