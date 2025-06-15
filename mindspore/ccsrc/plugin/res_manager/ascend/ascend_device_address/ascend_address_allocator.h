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

#ifndef MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ADDRESS_ALLOCATOR_H
#define MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ADDRESS_ALLOCATOR_H

#include <memory>
#include <vector>
#include "common/device_address.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_manager.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_pool.h"
#include "plugin/res_manager/ascend/swap_manager/swap_manager.h"

namespace mindspore {
namespace device {
namespace ascend {

class AscendAddressAllocator : public AddressAllocator {
 public:
  AscendAddressAllocator(std::shared_ptr<MemoryManager> mem_manager, std::shared_ptr<SwapManager> swap_manager)
      : AddressAllocator(mem_manager), swap_manager_(swap_manager) {}

  void *Alloc(size_t size, uint32_t stream_id) override;
  void Free(void *address_ptr) override;

  std::vector<void *> AllocContinuousMemory(const std::vector<size_t> &size_list, uint32_t stream_id) override;
  void FreePartMemorys(const std::vector<void *> &free_addrs, const std::vector<void *> &keep_addrs,
                       const std::vector<size_t> &keep_addr_sizes) override;
  void DefragMemory() override;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_RES_MANAGER_ASCEND_ADDRESS_ALLOCATOR_H
