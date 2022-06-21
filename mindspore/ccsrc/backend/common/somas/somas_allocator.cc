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

#include "backend/common/somas/somas_allocator.h"
#include <stack>
#include <algorithm>
#include <vector>
#include <memory>

namespace mindspore {
namespace somas {
bool SomasAllocator::Allocate(const DeviceContext &device_context, std::vector<KernelGraph *> graphs) {
  if (graphs.empty()) {
    return true;
  }

  if (AllocateSingleBlock(device_context, graphs)) {
    MS_LOG(INFO) << "Allocate device memory from single block success.";
  } else if (AllocateMultiBlock(device_context, graphs)) {
    MS_LOG(INFO) << "Allocate device memory from " << memory_block_list_.size() << " block success.";
  } else {
    MS_LOG(INFO) << "Allocate device memory failed, graph memory size info:";
    for (auto &graph : graphs) {
      MS_LOG(INFO) << "Graph id: " << graph->graph_id()
                   << " total somas memory size: " << graph->somas_total_mem_size();
    }
    return false;
  }
  return true;
}

bool SomasAllocator::AllocateSingleBlock(const DeviceContext &device_context, std::vector<KernelGraph *> graphs) {
  uint64_t max_graph_size = 0;
  for (auto &graph : graphs) {
    max_graph_size = std::max(max_graph_size, graph->somas_total_mem_size());
  }

  if (max_graph_size == 0) {
    MS_LOG(INFO) << "SOMAS total memory size is 0 in all graph.";
    return true;
  }

  auto memory_block = std::make_shared<MemoryBlock>(0, max_graph_size);
  memory_block_list_.push_back(memory_block);
  auto ret = MallocDeviceMemory(device_context);
  if (!ret) {
    MS_LOG(INFO) << "Allocate device memory from single block failed, max size of all graph is " << max_graph_size;
    for (auto block : memory_block_list_) {
      device_context.device_res_manager_->FreeMemory(block->device_address_.get());
    }
    memory_block_list_.clear();
    offset_block_map_.clear();
    return false;
  }
  PrintMemBlockInfo();
  return UpdateTensorDevicePtr(graphs);
}

bool SomasAllocator::MallocDeviceMemory(const DeviceContext &device_context) {
  std::sort(memory_block_list_.begin(), memory_block_list_.end(),
            [](const MemoryBlockPtr &block1, const MemoryBlockPtr &block2) {
              return (block1->size_ > block2->size_) ||
                     ((block1->size_ == block2->size_) && (block1->start_offset_ < block2->start_offset_));
            });

  bool ret = true;
  for (auto &block : memory_block_list_) {
    auto device_addr = device_context.device_res_manager_->CreateDeviceAddress(
      nullptr, block->size_, kOpFormat_DEFAULT, kNumberTypeInt8, {static_cast<int64_t>(block->size_)});
    MS_EXCEPTION_IF_NULL(device_addr);
    ret = device_context.device_res_manager_->AllocateMemory(device_addr.get());
    if (!ret) {
      MS_LOG(ERROR) << "Failed to malloc device memory, block start offset: " << block->start_offset_
                    << ", size: " << block->size_;
      return false;
    } else {
      MS_LOG(INFO) << "Allocate " << block->size_ << " Bytes device memory from "
                   << device_context.device_context_key().device_name_
                   << " success, start address: " << device_addr->GetPtr();
    }
    device_addr->set_original_ref_count(SIZE_MAX);
    device_addr->set_is_ptr_persisted(true);
    block->device_address_ = device_addr;
    offset_block_map_[block->start_offset_] = block;
  }
  return ret;
}

bool SomasAllocator::UpdateTensorDevicePtr(std::vector<KernelGraph *> graphs) {
  bool ret = true;
  for (auto &graph : graphs) {
    ret = UpdateTensorDevicePtr(graph);
    if (!ret) {
      MS_LOG(ERROR) << "Update tensor device ptr failed for graph " << graph->graph_id();
    }
  }
  return ret;
}

bool SomasAllocator::UpdateTensorDevicePtr(KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (graph->somas_total_mem_size() == 0) {
    MS_LOG(INFO) << "SOMAS total memory size is 0 in graph " << graph->graph_id();
    return true;
  }

  auto kernels = graph->execution_order();
  for (auto &kernel : kernels) {
    auto kernel_info = dynamic_cast<device::KernelInfo *>(kernel->kernel_info());
    // get output address
    // @todo check or create device address
    auto output_addr_list = kernel_info->output_address_list();
    auto output_somas_result_list = kernel_info->somas_output_offset_aligned_size_list();
    if (output_addr_list.size() != output_somas_result_list.size()) {
      MS_LOG(ERROR) << "Mismatch Output address size and somas result for node " << kernel->fullname_with_scope()
                    << ": " << output_addr_list.size() << " vs " << output_somas_result_list.size();
    }
    for (size_t i = 0; i < output_somas_result_list.size(); i++) {
      auto somas_offset_aligned_size = output_somas_result_list[i];
      auto somas_offset = somas_offset_aligned_size.first;
      auto somas_aligned_size = somas_offset_aligned_size.second;
      auto device_addr = output_addr_list[i];
      if (somas_aligned_size > 0) {
        auto device_ptr = GetDevicePtr(somas_offset);
        auto ori_dev_ptr = device_addr->GetPtr();
        if (ori_dev_ptr != nullptr) {
          MS_LOG(WARNING) << "Overwrite " << kernel->fullname_with_scope() << "'s output" << i << "'s device ptr from "
                          << ori_dev_ptr << " to " << device_addr;
        }
        device_addr->set_ptr(device_ptr);
      }
    }

    // update workspace device address
    auto workspace_addr_list = kernel_info->workspace_address_list();
    auto workspace_somas_result_list = kernel_info->somas_workspace_offset_aligned_size_list();
    if (workspace_addr_list.size() != workspace_somas_result_list.size()) {
      MS_LOG(ERROR) << "Mismatch Workspace address size and somas result for node " << kernel->fullname_with_scope()
                    << ": " << workspace_addr_list.size() << " vs " << workspace_somas_result_list.size();
    }
    for (size_t i = 0; i < workspace_somas_result_list.size(); i++) {
      auto somas_offset_aligned_size = workspace_somas_result_list[i];
      auto somas_offset = somas_offset_aligned_size.first;
      auto somas_aligned_size = somas_offset_aligned_size.second;
      auto device_addr = workspace_addr_list[i];
      if (somas_aligned_size > 0) {
        auto device_ptr = GetDevicePtr(somas_offset);
        auto ori_dev_ptr = device_addr->GetPtr();
        if (ori_dev_ptr != nullptr) {
          MS_LOG(INFO) << "Overwrite " << kernel->fullname_with_scope() << "'s workspace" << i << "'s device ptr from "
                       << ori_dev_ptr << " to " << device_addr;
        }
        device_addr->set_ptr(device_ptr);
      }
    }
  }

  // add device address to graph to increase device address share ptr refcount
  // memory will be free when device address ptr deconstruct
  for (auto &block : memory_block_list_) {
    graph->AddToSomasDeviceMemoryList(block->device_address_);
  }

  return true;
}

void *SomasAllocator::GetDevicePtr(int64_t offset) {
  auto iter = offset_block_map_.upper_bound(offset);
  if (iter == offset_block_map_.begin()) {
    MS_LOG(ERROR) << "Can't find offset block for offset " << offset;
    return nullptr;
  }

  iter--;
  auto block = iter->second;
  auto offset_in_block = offset - block->start_offset_;
  void *start_ptr = const_cast<void *>(block->device_address_->GetPtr());
  auto device_ptr = static_cast<int8_t *>(start_ptr) + offset_in_block;
  return static_cast<void *>(device_ptr);
}

bool SomasAllocator::AllocateMultiBlock(const DeviceContext &device_context, std::vector<KernelGraph *> graphs) {
  std::vector<BlockPtr> block_list;
  GatherBlocks(graphs, &block_list);
  std::stack<BlockPtr> merged_blocks;
  MergeBlocks(&block_list, &merged_blocks);
  while (!merged_blocks.empty()) {
    auto block = merged_blocks.top();
    merged_blocks.pop();
    auto mem_block = std::make_shared<MemoryBlock>(block->start_offset_, block->size_);
    memory_block_list_.push_back(mem_block);
  }
  auto ret = MallocDeviceMemory(device_context);
  if (!ret) {
    MS_LOG(INFO) << "Allocate device memory from multi block failed.";
    PrintMemBlockInfo();
    for (auto block : memory_block_list_) {
      device_context.device_res_manager_->FreeMemory(block->device_address_.get());
    }
    memory_block_list_.clear();
    offset_block_map_.clear();
    return false;
  }
  PrintMemBlockInfo();
  return UpdateTensorDevicePtr(graphs);
}

void SomasAllocator::PrintMemBlockInfo() {
  MS_LOG(INFO) << "Memory block info:";
  for (auto &mem_block : this->memory_block_list_) {
    MS_LOG(INFO) << "start: " << mem_block->start_offset_ << ", end: " << mem_block->end_offset_
                 << ", size: " << mem_block->size_ << ", device start: " << mem_block->device_address_->GetPtr()
                 << ", device end: "
                 << static_cast<void *>(
                      static_cast<uint8_t *>(const_cast<void *>(mem_block->device_address_->GetPtr())) +
                      mem_block->size_);
  }
}

void SomasAllocator::MergeBlocks(std::vector<BlockPtr> *block_list, std::stack<BlockPtr> *merged_blocks) const {
  if (block_list->empty()) {
    MS_LOG(INFO) << "No block to merge.";
    return;
  }

  std::sort(block_list->begin(), block_list->end(), [](const BlockPtr &block1, const BlockPtr &block2) {
    return (block1->start_offset_ < block2->start_offset_) ||
           ((block1->start_offset_ == block2->start_offset_) && (block1->end_offset_ < block2->end_offset_));
  });
  auto first_block = std::make_shared<Block>((*block_list)[0]->start_offset_, (*block_list)[0]->size_);
  merged_blocks->push(first_block);
  for (size_t i = 1; i < block_list->size(); i++) {
    BlockPtr &top = merged_blocks->top();
    auto &block = (*block_list)[i];
    if (block->start_offset_ >= top->end_offset_) {
      auto block_copy = std::make_shared<Block>(block->start_offset_, block->size_);
      merged_blocks->push(block_copy);
    } else if (block->end_offset_ > top->end_offset_) {
      top->end_offset_ = block->end_offset_;
      top->size_ = top->end_offset_ - top->start_offset_;
    }
  }
}

void SomasAllocator::GatherBlocks(const std::vector<KernelGraph *> &graphs, std::vector<BlockPtr> *block_list) const {
  for (auto &graph : graphs) {
    if (graph->somas_total_mem_size() == 0) {
      continue;
    }

    auto kernels = graph->execution_order();
    for (auto &kernel : kernels) {
      auto kernel_info = dynamic_cast<device::KernelInfo *>(kernel->kernel_info());

      auto output_addr_list = kernel_info->output_address_list();
      for (size_t i = 0; i < output_addr_list.size(); i++) {
        auto somas_offset_aligned_size = kernel_info->somas_output_offset_aligned_size_list()[i];
        auto somas_offset = somas_offset_aligned_size.first;
        auto somas_aligned_size = somas_offset_aligned_size.second;
        if (somas_aligned_size > 0) {
          auto block = std::make_shared<Block>(somas_offset, somas_aligned_size);
          block_list->push_back(block);
        }
      }

      auto workspace_addr_list = kernel_info->workspace_address_list();
      for (size_t i = 0; i < workspace_addr_list.size(); i++) {
        auto somas_offset_aligned_size = kernel_info->somas_workspace_offset_aligned_size_list()[i];
        auto somas_offset = somas_offset_aligned_size.first;
        auto somas_aligned_size = somas_offset_aligned_size.second;
        if (somas_aligned_size > 0) {
          auto block = std::make_shared<Block>(somas_offset, somas_aligned_size);
          block_list->push_back(block);
        }
      }
    }
  }
}
}  // namespace somas
}  // namespace mindspore
