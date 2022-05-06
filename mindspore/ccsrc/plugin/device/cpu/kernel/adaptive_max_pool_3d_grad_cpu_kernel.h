/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_H_

#include <algorithm>
#include <numeric>
#include <iostream>
#include <vector>
#include <memory>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class AdaptiveMaxPool3dGradCpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  AdaptiveMaxPool3dGradCpuKernelMod() = default;
  ~AdaptiveMaxPool3dGradCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  };

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  std::vector<size_t> input_grad_shape;
  std::vector<size_t> input_x_shape;
  std::vector<size_t> input_argmax_shape;
  std::vector<size_t> output_shape;
  TypeId input_grad_dtype;
  TypeId input_x_dtype;
  TypeId input_argmax_dtype;
  TypeId output_dtype;
  const size_t kInputNum = 3;
  const size_t kOutputNum = 1;
  using AdaptiveMaxPool3dGradFunc =
    std::function<bool(AdaptiveMaxPool3dGradCpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, AdaptiveMaxPool3dGradFunc>> func_list_;
  AdaptiveMaxPool3dGradFunc kernel_func_;

  template <typename T1, typename T2>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_H_
