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

#include "plugin/device/ascend/hal/device/ascend_pin_memory_allocator.h"
#include "utils/log_adapter.h"
#include "acl/acl_rt.h"

namespace mindspore {
namespace device {
void *AscendPinMemoryAllocator::allocate(size_t size) {
  std::lock_guard<std::mutex> lock(mutex_);

  // search for the smallest block which can hold this allocation
  void *ptr = nullptr;
  Block search_key(size);
  auto it = available_.lower_bound(search_key);
  if (it != available_.end()) {
      Block &block = blocks_.at(it->ptr);
      if (block.allocated) {
        MS_LOG(ERROR) << "block is already allocated.";
        return nullptr;
      }
      block.allocated = true;
      ptr = block.ptr;
      available_.erase(it);
      // MS_LOG(WARNING) << "reuse blocks. available size: " << available_.size() << ", block size: " << blocks_.size();
      return ptr;
  }

  auto err = aclrtMallocHost((void **)&ptr, size);
  MS_LOG(WARNING) << "alloc new block. aclrtMallocHost size: " << size;
  if (err != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "aclrtMallocHost failed, size: " << size << "error: " << err;
    return nullptr;
  }

  blocks_.insert({ptr, Block(size, ptr, true)});
  // MS_LOG(WARNING) << "alloc new block. blocks size: " << blocks_.size();
  return ptr;
}

void AscendPinMemoryAllocator::free(void *ptr) {
  if (ptr == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  auto it = blocks_.find(ptr);
  if (it == blocks_.end() || it->second.allocated == false) {
    MS_LOG(ERROR) << "ptr not allocated.";
  }

  Block &block = it->second;
  block.allocated = false;
  available_.insert(block);
  MS_LOG(WARNING) << "free block. available size: " << available_.size();
}

AscendPinMemoryAllocator::~AscendPinMemoryAllocator() {
  std::lock_guard<std::mutex> lock(mutex_);

  available_.clear();
  for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
    Block &block = it->second;
    if (aclrtFreeHost(block.ptr) != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "free host pin failed!";
    }
  }
  blocks_.clear();
}

MS_REGISTER_PIN_MEMORY_ALLOCATOR_MANAGER(Ascend, "Ascend", AscendPinMemoryAllocator);
}  // namespace device
}  // namespace mindspore
