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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_PIN_MEMORY_ALLOCATOR_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_PIN_MEMORY_ALLOCATOR_H_

#include "ir/pin_memory_allocator.h"
#include <mutex>
#include <unordered_map>
#include <set>
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {

struct Block {
    size_t size; // allocation size
    void *ptr;   // host memory pointeiir
    bool allocated;

    explicit Block(size_t size, void *ptr = nullptr, bool allocated = false)
      : size(size), ptr(ptr), allocated(allocated) {}
};

static bool BlockComparator(const Block &a, const Block &b)
{
    // sort by size, break ties with pointer
    if (a.size != b.size) {
        return a.size < b.size;
    }
    return reinterpret_cast<uintptr_t>(a.ptr) < reinterpret_cast<uintptr_t>(b.ptr);
}

class AscendPinMemoryAllocator : public PinMemoryAllocator {
  using Comparison = bool (*)(const Block &, const Block &);
 public:
 AscendPinMemoryAllocator() : available_(BlockComparator) {}
  ~AscendPinMemoryAllocator();

  void *allocate(size_t size) override;
  void free(void *ptr) override;

 private:
  std::mutex mutex_;
  std::unordered_map<void *, Block> blocks_;
  std::set<Block, Comparison> available_;
};

}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_PIN_MEMORY_ALLOCATOR_H_
