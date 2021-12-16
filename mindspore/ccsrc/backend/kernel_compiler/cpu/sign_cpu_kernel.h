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

#ifndef SIGN_CPU_KERNELS_H_
#define SIGN_CPU_KERNELS_H_

#include <vector>

#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class SignCPUKernel : public CPUKernel {
 public:
  SignCPUKernel() = default;
  ~SignCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs,
              const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> inputShape;
  std::vector<size_t> outputShape;
  uint64_t tensor_size_ = 1;
  CNodeWeakPtr node_wpt_;
  TypeId inputType;
  TypeId outputType;

  template <typename T>
  bool SignCompute(const std::vector<AddressPtr> &inputs,
                   const std::vector<AddressPtr> &outputs);

  template <typename T>
  bool SignComputeComplex(const std::vector<AddressPtr> &inputs,
                          const std::vector<AddressPtr> &outputs);
};
MS_REG_CPU_KERNEL(Sign,
                  KernelAttr()
                      .AddInputAttr(kNumberTypeFloat32)
                      .AddOutputAttr(kNumberTypeFloat32),
                  SignCPUKernel);

MS_REG_CPU_KERNEL(
    Sign,
    KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    SignCPUKernel);

MS_REG_CPU_KERNEL(
    Sign,
    KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
    SignCPUKernel);

MS_REG_CPU_KERNEL(
    Sign,
    KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    SignCPUKernel);

MS_REG_CPU_KERNEL(Sign,
                  KernelAttr()
                      .AddInputAttr(kNumberTypeFloat16)
                      .AddOutputAttr(kNumberTypeFloat16),
                  SignCPUKernel);

MS_REG_CPU_KERNEL(Sign,
                  KernelAttr()
                      .AddInputAttr(kNumberTypeFloat64)
                      .AddOutputAttr(kNumberTypeFloat64),
                  SignCPUKernel);
}  // namespace kernel
}  // namespace mindspore
#endif
