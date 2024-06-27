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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_OUT_H
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_OUT_H

#include "plugin/device/ascend/kernel/rts/swap.h"

namespace mindspore {
namespace kernel {
class SwapOut : public Swap {
public:
  SwapOut() = default;
  ~SwapOut() override {};
  bool Init(const AnfNodePtr &anf_node) override;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;

private:
  void *MallocHostMem(KernelTensor *src_tensor);
  bool MemCpyD2H(KernelTensor *src_tensor, void *host_ptr, void *stream_ptr);
  bool SwapOutTensor(KernelTensor *src_tensor, size_t idx, void *stream_ptr);
};
MS_REG_RTKERNEL(swapout, SwapOut);
} // namespace mindspore
} // namespace kernel
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RTS_SWAP_OUT_H