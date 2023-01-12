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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_NPU_V3_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_NPU_V3_KERNEL_MOD_H_

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_mod.h"
#include "plugin/device/ascend/kernel/tbe/tbe_utils.h"

namespace mindspore {
namespace kernel {
class NpuV3KernelMod : public TbeKernelMod {
 public:
  NpuV3KernelMod(KernelPackPtr kernel_pack, const AnfNodePtr &anf_node_ptr) : TbeKernelMod(kernel_pack, anf_node_ptr) {}
  ~NpuV3KernelMod() override = default;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  std::vector<TaskInfoPtr> GenTask(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
                                   const std::vector<AddressPtr> &outputs, uint32_t stream_id) override;
  void GetRealIOAddress(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs,
                        std::vector<AddressPtr> &real_inputs, std::vector<AddressPtr> &real_outputs) const;
};

using NpuV3KernelModPtr = std::shared_ptr<NpuV3KernelMod>;
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_NPU_V3_KERNEL_MOD_H_
