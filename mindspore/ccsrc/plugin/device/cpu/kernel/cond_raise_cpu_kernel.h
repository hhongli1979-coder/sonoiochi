/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COND_RAISE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COND_RAISE_CPU_KERNEL_H_

#include <memory>
#include <vector>
#include <utility>
#include <map>
#include <tuple>
#include <unordered_map>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class CondRaiseCpuKernelMod : public NativeCpuKernelMod {
 public:
  CondRaiseCpuKernelMod() = default;
  ~CondRaiseCpuKernelMod() override = default;

  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs) override;

  bool Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

  int Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T>
  void LaunchKernel(size_t index, const std::vector<kernel::KernelTensor *> &inputs, std::ostringstream &oss);
  using CondRaiseFunc = std::function<void(CondRaiseCpuKernelMod *, size_t, const std::vector<kernel::KernelTensor *> &,
                                           std::ostringstream &)>;
  static std::map<TypeId, CondRaiseCpuKernelMod::CondRaiseFunc> func_map_;
  CondRaiseFunc kernel_func_;

  std::vector<ShapeVector> input_shapes_;
  std::vector<size_t> input_sizes_;
  std::vector<TypeId> data_types_;

  std::unordered_map<int64_t, int64_t> value_type_;
  std::vector<std::tuple<size_t, TypeId>> input_info_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_COND_RAISE_CPU_KERNEL_H_
