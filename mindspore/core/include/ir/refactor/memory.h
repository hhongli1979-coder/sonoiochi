//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MEMORY_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MEMORY_H_

#include <cstddef>
#include <utility>
#include "include/mindapi/base/macros.h"

namespace mindspore {
namespace tensor {
enum class MS_CORE_API DeviceType {
  kCPU,
  kGPU,
  kAscend,
};

struct MS_CORE_API MemBlock {
  MemBlock(size_t byte_size, void *ptr, DeviceType device_type)
      : byte_size_(byte_size), ptr_(ptr), device_type_(device_type) {}
  MemBlock(MemBlock &&mem_block) noexcept
      : byte_size_(mem_block.byte_size_), ptr_(mem_block.ptr_), device_type_(mem_block.device_type_) {}
  size_t byte_size_{0};
  void *ptr_{nullptr};
  DeviceType device_type_;
};

class MS_CORE_API Allocator {
 public:
  virtual MemBlock allocate(size_t bytes) = 0;
  virtual void deallocate(void *ptr) = 0;
};

class MS_CORE_API Memory {
 public:
  Memory(MemBlock mem_block, Allocator *allocator) : mem_block_(std::move(mem_block)), allocator_(allocator) {}
 private:
  MemBlock mem_block_;
  Allocator *allocator_;
};
}
}
#endif //MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MEMORY_H_
