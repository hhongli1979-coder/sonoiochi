/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "inner_allocator.h"
#include <utility>
#include <iostream>


namespace mindspore {

DefaultAllocator::DefaultAllocator(size_t aligned_size) { aligned_size_ = aligned_size; }

DefaultAllocator::~DefaultAllocator() { Clear(); }

bool DefaultAllocator::ReuseMemory(size_t free_size, size_t size) {
  return free_size >= size &&
         (free_size <= (size >= UINT32_MAX / (1ul << shiftFactor_) ? UINT32_MAX : size << shiftFactor_));
}

void *DefaultAllocator::Malloc(size_t size) {
  
  auto iter = freeList_.lower_bound(size);
  if (iter != freeList_.end() && ReuseMemory(iter->second->size, size)) {
    auto membuf = iter->second;
    freeList_.erase(iter);
    allocatedList_.insert(std::make_pair(size, membuf));
    return membuf->buf;
  }
  auto membuf = reinterpret_cast<MemBuf *>(malloc(sizeof(MemBuf)));
  if (membuf == nullptr) {
   std::cout << "malloc membuf return nullptr";
    return nullptr;
  }
  this->total_malloc_ += sizeof(MemBuf) + size + aligned_size_;
  this->total_size_ += size;
  membuf->size = size;
  membuf->buf = reinterpret_cast<char *>(membuf);
  auto bufPtr = membuf->buf;
  allocatedList_.insert(std::make_pair(size, membuf));
  return bufPtr;
}

void DefaultAllocator::Free(size_t size) {
  auto iter = allocatedList_.find(size);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    allocatedList_.erase(iter);
    freeList_.insert(std::make_pair(size, membuf));
    return;
  }
}


void DefaultAllocator::Clear() {

  for (auto &it : allocatedList_) {
    free(it.second);
  }
  allocatedList_.clear();

  for (auto &it : freeList_) {
    free(it.second);
  }
  freeList_.clear();
}
}  // namespace mindspore
