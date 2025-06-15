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

#include "plugin/res_manager/ascend/ascend_device_address/ascend_address_allocator.h"
#include "plugin/res_manager/ascend/ascend_device_address/ascend_device_address.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
void *AscendAddressAllocator::Alloc(size_t size, uint32_t stream_id) {
  MS_EXCEPTION_IF_NULL(mem_manager_);
  return mem_manager_->MallocMemFromMemPool(size, from_persistent_mem_, need_recycle_, stream_id);
}

void AscendAddressAllocator::Free(void *address_ptr) {
  MS_EXCEPTION_IF_NULL(mem_manager_);
  MS_EXCEPTION_IF_NULL(address_ptr);
  mem_manager_->FreeMemFromMemPool(address_ptr);
}

std::vector<void *> AscendAddressAllocator::AllocContinuousMemory(const std::vector<size_t> &size_list,
                                                                  uint32_t stream_id) {
  MS_EXCEPTION_IF_NULL(mem_manager_);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);

  AscendHalManager::GetInstance().SetContext(device_id);
  return mem_manager_->MallocContinuousMemFromMemPool(size_list, stream_id);
}

void AscendAddressAllocator::FreePartMemorys(const std::vector<void *> &free_addrs,
                                             const std::vector<void *> &keep_addrs,
                                             const std::vector<size_t> &keep_addr_sizes) {
  AscendMemoryPool::GetInstance().FreePartTensorMems(free_addrs, keep_addrs, keep_addr_sizes);
}

void AscendAddressAllocator::DefragMemory() { AscendMemoryPool::GetInstance().DefragMemory(); }

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
