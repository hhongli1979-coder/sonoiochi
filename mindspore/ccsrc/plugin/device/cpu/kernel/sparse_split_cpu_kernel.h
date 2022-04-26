/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_SPLIT_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SPARSE_SPLIT_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
class SparseSplitCpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  SparseSplitCpuKernelMod() = default;
  ~SparseSplitCpuKernelMod() = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);

  template <typename T>
  void InitIOSize(const CNodePtr &kernel_node);

  using SparseSplitFunc = std::function<bool(SparseSplitCpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                                             const std::vector<AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  using InitIOFunc = std::function<void(SparseSplitCpuKernelMod *, const CNodePtr &)>;

  void InitInputOutputSize(const CNodePtr &kernel_node) override { init_io_func_(this, kernel_node); }
  static std::vector<std::tuple<KernelAttr, SparseSplitFunc, InitIOFunc>> func_list_;
  SparseSplitFunc kernel_func_;
  InitIOFunc init_io_func_;
  int64_t num_split_ = 1;
  int64_t split_dim_ = 1;
  CNodePtr node_ptr_;
};

}  // namespace kernel
}  // namespace mindspore
#endif