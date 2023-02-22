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

#include "runtime/device/gsm/gsm_host_mem_pool.h"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {

GSMHostMemPool::~GSMHostMemPool() {
  if (!host_mem_map_.empty()) {
    MS_LOG(EXCEPTION) << "There is memory in use that is not freed";
  }
  for (auto iter = cached_mem_map_.begin(); iter != cached_mem_map_.end(); iter++) {
    auto &mem_que = iter->second;
    while (!mem_que.empty()) {
      auto ptr = mem_que.front();
      mem_que.pop();
      free(ptr);
    }
  }
}

size_t GSMHostMemPool::AlignMemorySize(size_t size) const {
  size_t align_size = ((size + aligment_ - 1) / aligment_) * aligment_;
  return align_size;
}

void *GSMHostMemPool::Malloc(size_t size) override {
  size_t align_size = AlignMemorySize(size);
  std::lock_guard<std::mutex> locker(mutex_);
  auto &mem_que = cached_mem_map_[align_size];
  if (!mem_que.empty()) {
    auto ptr = mem_que.front();
    mem_que.pop();
    return ptr;
  }
  void *ptr = nullptr;
  if (used_size_ + align_size > max_size_) {
    MS_LOG(ERROR) << "The memory pool exceeds the maximum limit max_szie_: " << max_size_;
    return nullptr;
  }
  auto status = posix_memalign(ptr, alignment_, align_size);
  if (status != 0) {
    MS_LOG(ERROR) << "The memory pool Malloc failed";
    if (ptr != nullptr) {
      free(ptr);
    }
    return nullptr;
  }
  used_size_ += align_size;
  host_mem_map_[ptr] = align_size;
  return ptr;
}

void *GSMHostMemPool::Free(const void *ptr) override {
  if (ptr == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> locker(mutex_);
  auto align_size = host_mem_map_[ptr];
  if (align_size == 0) {
    MS_LOG(WARNING) << "The ptr is not Malloced by this pool,ptr:" << ptr;
    return;
  }
  cached_mem_map_[align_size].empalce(ptr);
}

}  // namespace device
}  // namespace mindspore
