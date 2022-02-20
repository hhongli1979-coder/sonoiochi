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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCATTER_ND_MAX_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCATTER_ND_MAX_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include <unordered_map>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
struct ComputeParams {
  T *x_{nullptr};
  S *indices_{nullptr};
  T *updates_{nullptr};
  int unit_size_{0};
  int indices_unit_rank_{0};
  std::vector<int> *out_strides_{nullptr};
  int indices_mem_size_{0};
  size_t x_mem_size_{0};
};

class ScatterMaxCpuKernelMod : public NativeCpuKernelMod {
 public:
  ScatterMaxCpuKernelMod() = default;
  ~ScatterMaxCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 protected:
  virtual void *ScatterMaxRealData(const std::vector<AddressPtr> &inputs,
                                   const std::vector<kernel::AddressPtr> &outputs) = 0;

 private:
  template <typename T, typename S>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);
  template <typename T>
  bool DoComputeWithIndicesType(const std::vector<kernel::AddressPtr> &inputs,
                                const std::vector<kernel::AddressPtr> &outputs, TypeId indices_dtype_);

  TypeId dtype_{kTypeUnknown};
  TypeId indices_dtype_{kTypeUnknown};
  int unit_size_{0};
  size_t num_units_{0};
  int indices_unit_rank_{0};
  std::vector<int> out_strides_;
};

class ScatterNdMaxCpuKernelMod : public ScatterMaxCpuKernelMod {
 protected:
  void *ScatterMaxRealData(const std::vector<AddressPtr> &inputs,
                           const std::vector<kernel::AddressPtr> &outputs) override;

  std::vector<KernelAttr> GetOpSupport() override;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCATTER_ND_Max_CPU_KERNEL_H_
