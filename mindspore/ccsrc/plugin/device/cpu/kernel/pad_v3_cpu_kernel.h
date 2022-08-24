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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PAD_V3_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PAD_V3_CPU_KERNEL_H_

#include <algorithm>
#include <array>
#include <complex>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class PadV3CpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  PadV3CpuKernelMod() = default;
  ~PadV3CpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  };

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T, typename S>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);

  template <typename T>
  std::vector<std::pair<int64_t, int64_t>> GetPaddings(const std::vector<AddressPtr> &inputs);

  template <typename T>
  std::vector<T> GetIntputsVal(const std::vector<AddressPtr> &inputs,
                               const std::vector<std::pair<int64_t, int64_t>> &paddings);

  template <typename T>
  void SolveReflect(const std::vector<int64_t> output_strides, T *outputs_addr,
                    const std::vector<int64_t> output_pos_in, std::vector<std::pair<int64_t, int64_t>> paddings);

  template <typename T>
  void SolveEdge(const std::vector<int64_t> output_strides, T *outputs_addr, const std::vector<int64_t> output_pos_in,
                 std::vector<std::pair<int64_t, int64_t>> paddings);

  template <typename T>
  std::vector<int64_t> GetOutputPos(const std::vector<std::pair<int64_t, int64_t>> index, T *outputs_addr,
                                    const std::vector<T> inputs_addr);

  using SelectFunc =
    std::function<bool(PadV3CpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, SelectFunc>> func_list_;
  SelectFunc kernel_func_;

  TypeId dtype_{kTypeUnknown};
  TypeId pad_dtype_{kTypeUnknown};
  int64_t num_paddings_{0};
  int64_t input_elements_{1};
  int64_t output_elements_{1};
  int64_t dims_{0};
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> output_shape_;
  std::string mode_;
  bool paddings_contiguous_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PAD_V3_CPU_KERNEL_H_
