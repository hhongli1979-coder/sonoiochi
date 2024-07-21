/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_H
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_H

#include "plugin/device/ascend/kernel/rts/rt_kernel.h"

#include "runtime/device/gsm/swap_manager.h"

namespace mindspore {
namespace kernel {
class Swap : public RtKernel {
public:
  Swap() = default;
  ~Swap() override {}
  bool Init(const AnfNodePtr &anf_node) override;

protected:
  void GetSwapKey(const AnfNodePtr &anf_node);
  void GetSwapTemporarily(const AnfNodePtr &anf_node);
  void GetSwapSize(const AnfNodePtr &anf_node);
  device::SwapManagerPtr GetSwapManager(KernelTensor *tensor);

  std::vector<int64_t> swap_key_;
  std::vector<bool> swap_temporarily_;
  std::vector<size_t> swap_size_;
};
} // namespace mindspore
} // namespace kernel
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_H