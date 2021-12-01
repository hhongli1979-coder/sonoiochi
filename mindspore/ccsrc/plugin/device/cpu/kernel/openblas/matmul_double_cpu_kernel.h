/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_OPENBLAS_MATMUL_DOUBLE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_OPENBLAS_MATMUL_DOUBLE_CPU_KERNEL_H_

#include <vector>
#include "openblas/cblas.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class MatmulDoubleCpuKernelMod : public NativeCpuKernelMod {
 public:
  MatmulDoubleCpuKernelMod() = default;
  ~MatmulDoubleCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  const CBLAS_ORDER order_{CblasRowMajor};
  CBLAS_TRANSPOSE trans_a_{CblasNoTrans};
  CBLAS_TRANSPOSE trans_b_{CblasNoTrans};
  blasint M_{0};
  blasint N_{0};
  blasint K_{0};
  const double alpha_{1};
  const double beta_{0};
  blasint lda_{0};
  blasint ldb_{0};
  blasint ldc_{0};
};

MS_REG_CPU_KERNEL(
  MatMul,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
  MatmulDoubleCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_OPENBLAS_MATMUL_DOUBLE_CPU_KERNEL_H_
