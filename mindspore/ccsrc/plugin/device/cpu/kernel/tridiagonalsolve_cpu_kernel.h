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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_TRIDIAGONAL_SOLVE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_TRIDIAGONAL_SOLVE_CPU_KERNEL_H_

#include <complex>
#include <memory>
#include <unordered_map>
#include <vector>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class TridiagonalSolveCPUKernel : public NativeCpuKernelMod {
 public:
  TridiagonalSolveCPUKernel() = default;
  ~TridiagonalSolveCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  CNodeWeakPtr node_wpt_;
  bool partial_pivoting_{false};
  bool res_;
  TypeId diag_dtype_{kTypeUnknown};
  TypeId rhs_dtype_{kTypeUnknown};
  TypeId dtype_{kTypeUnknown};
  int batch_;
  int n_;
  int32_t diags_size_;
  int32_t rhs_size_;

  bool CheckInputValue_(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
  bool ChooseDataType_(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs, size_t nth_batch,
                       int i);
  template <typename T>
  bool DoComputeWithPartPivoting_(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs,
                                  size_t nth_batch, int i);
  template <typename T>
  bool DoComputeWithoutPartPivoting_(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs,
                                     size_t nth_batch, int i);
};

MS_REG_CPU_KERNEL(
  TridiagonalSolve,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
  TridiagonalSolveCPUKernel);
MS_REG_CPU_KERNEL(
  TridiagonalSolve,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
  TridiagonalSolveCPUKernel);
MS_REG_CPU_KERNEL(TridiagonalSolve,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeComplex64)
                    .AddInputAttr(kNumberTypeComplex64)
                    .AddOutputAttr(kNumberTypeComplex64),
                  TridiagonalSolveCPUKernel);
MS_REG_CPU_KERNEL(TridiagonalSolve,
                  KernelAttr()
                    .AddInputAttr(kNumberTypeComplex128)
                    .AddInputAttr(kNumberTypeComplex128)
                    .AddOutputAttr(kNumberTypeComplex128),
                  TridiagonalSolveCPUKernel);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_TRIDIAGONAL_SOLVE_CPU_KERNEL_H_
