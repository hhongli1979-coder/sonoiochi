/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_OPENBLAS_MATMUL_DOULE_CPU_KERNEL_FUNC_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_OPENBLAS_MATMUL_DOULE_CPU_KERNEL_FUNC_H_

#include <string>
#include <vector>
#include "openblas/cblas.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"

namespace mindspore {
namespace kernel {
class MatmulDoubleCpuKernelFunc : public DeprecatedCpuKernelFunc {
 public:
  MatmulDoubleCpuKernelFunc() = default;
  ~MatmulDoubleCpuKernelFunc() override = default;

  void InitFunc(const CNodePtr &kernel_node) override;
  bool RunFunc(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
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
  std::string kernel_name_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_OPENBLAS_MATMUL_DOULE_CPU_KERNEL_FUNC_H_
