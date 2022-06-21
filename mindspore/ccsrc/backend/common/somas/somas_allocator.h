/**
 * Copyright 2022 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_SOMAS_SOMAS_ALLOCATOR_H
#define MINDSPORE_CCSRC_BACKEND_COMMON_SOMAS_SOMAS_ALLOCATOR_H

#include <stack>
#include <vector>
#include <map>
#include <memory>
#include "backend/common/session/kernel_graph.h"
#include "runtime/hardware/device_context.h"

namespace mindspore {
namespace somas {
using DeviceContext = device::DeviceContext;
using KernelGraph = session::KernelGraph;
struct Block {
  size_t start_offset_;
  size_t size_;
  size_t end_offset_;

  Block(size_t start, size_t size) : start_offset_(start), size_(size) { end_offset_ = start_offset_ + size_; }
};
using BlockPtr = std::shared_ptr<Block>;

struct MemoryBlock {
  size_t start_offset_;
  size_t size_;
  size_t end_offset_;
  device::DeviceAddressPtr device_address_;

  MemoryBlock(size_t start, size_t size) : start_offset_(start), size_(size) {
    end_offset_ = start_offset_ + size_;
    device_address_ = nullptr;
  }
};
using MemoryBlockPtr = std::shared_ptr<MemoryBlock>;

class SomasAllocator {
 public:
  SomasAllocator() = default;
  ~SomasAllocator() {
    memory_block_list_.clear();
    offset_block_map_.clear();
  }

  bool Allocate(const DeviceContext &device_context, std::vector<KernelGraph *> graphs);

 private:
  std::vector<MemoryBlockPtr> memory_block_list_{};
  std::map<int64_t, MemoryBlockPtr> offset_block_map_{};

  bool AllocateSingleBlock(const DeviceContext &device_context, std::vector<KernelGraph *> graphs);
  bool AllocateMultiBlock(const DeviceContext &device_context, std::vector<KernelGraph *> graphs);
  bool MallocDeviceMemory(const DeviceContext &device_context);
  bool UpdateTensorDevicePtr(std::vector<KernelGraph *> graphs);
  bool UpdateTensorDevicePtr(KernelGraph *graph);
  void *GetDevicePtr(int64_t offset);
  void GatherBlocks(const std::vector<KernelGraph *> &graphs, std::vector<BlockPtr> *block_list) const;
  void MergeBlocks(std::vector<BlockPtr> *block_list, std::stack<BlockPtr> *merged_blocks) const;
  void PrintMemBlockInfo();
};
}  // namespace somas
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_SOMAS_SOMAS_ALLOCATOR_H
