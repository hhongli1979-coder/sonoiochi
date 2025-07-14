/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_CPU_CPU_ALLOCATOR_H_
#define MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_CPU_CPU_ALLOCATOR_H_

#include "plugin/res_manager/cpu/visible.h"
#include "runtime/device/res_manager/allocator.h"

namespace mindspore {
namespace device {
namespace cpu {
class CPU_RES_MANAGER_EXPORT CPUAllocator : public Allocator {
 public:
  void Initialize() override;
  void Finalize() override;

  void *Alloc(size_t size, uint32_t stream_id = kDefaultStreamIndex) const override;
  void Free(void *address_ptr) const override;

  std::vector<void *> AllocateContinuousMemory(const std::vector<size_t> &size_list,
                                               uint32_t stream_id = kDefaultStreamIndex) const override;
  std::pair<std::vector<size_t>, std::vector<size_t>> AllocDeviceMemoryForTensorList(
    const std::vector<tensor::TensorPtr> &tensor_list, bool enable_mem_align) override;
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
#endif