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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AVG_POOL_3D_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AVG_POOL_3D_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include "backend/kernel_compiler/cpu/mkldnn/mkl_cpu_kernel.h"

namespace mindspore {
namespace kernel {
class AvgPool3dCPUKernel : public MKLCPUKernel {
 public:
  AvgPool3dCPUKernel() = default;
  ~AvgPool3dCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

  template <typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);

 private:
  TypeId data_type_{kTypeUnknown};
  size_t batches_{0};
  size_t channels_{0};
  std::vector<size_t> in_size_;
  std::vector<size_t> out_size_;
  std::vector<size_t> kernel_size_;
  std::vector<size_t> stride_size_;
  std::vector<size_t> padding_l_;
  std::vector<size_t> padding_r_;
  bool ceil_mode_{false};
  bool count_include_pad_{true};
  int64_t divisor_override_{0};
};

MS_REG_CPU_KERNEL(AvgPool3D, KernelAttr(), AvgPool3dCPUKernel);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AVG_POOL_3D_CPU_KERNEL_H_
