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

#include "backend/common/graph_kernel/symbol_engine/shape_packet_kernel_mod.h"

#include <algorithm>
#include <functional>
#include <list>
#include <map>
#include <tuple>
#include <utility>

#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "mindspore/core/ops/array_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
class DynamicMemManager : public BaseMemManager {
 public:
  enum class State { kIdle = 0, kInUse };

  struct Buffer {
    Buffer(size_t o, size_t s, State t) : base_offset(o), size(s), state(t) {}
    ~Buffer() = default;

    size_t base_offset{0};
    size_t size{0};
    State state{State::kIdle};
  };
  using BufferPtr = std::shared_ptr<Buffer>;

  struct Block {
    Block(size_t o, size_t s) : base_offset(o), size(s) {}
    ~Block() { mem_bufs.clear(); }

    size_t base_offset{0};
    size_t size{0};
    std::map<size_t, BufferPtr> mem_bufs;
  };
  using BlockPtr = std::shared_ptr<Block>;

  DynamicMemManager() = default;
  ~DynamicMemManager() override { ReInit(); }

  void ReInit() override {
    total_size_ = 0;
    idle_mem_buffers_.clear();
    mem_blocks_.clear();
    block_idx_map_.clear();
    is_whole_mem_ = false;
  }

  size_t AllocMem(size_t size) override {
    size = AlignSize(size);
    auto buf = FindIdleMemBufToUse(size);
    if (buf == nullptr) {
      // Allocate new buffer and treat it as a new block.
      auto offset = total_size_;
      auto new_block = std::make_shared<Block>(offset, size);
      buf = std::make_shared<Buffer>(offset, size, State::kInUse);
      (void)new_block->mem_bufs.emplace(offset, buf);
      (void)block_idx_map_.emplace(offset, mem_blocks_.size());
      mem_blocks_.push_back(new_block);

      total_size_ += size;
    }
    MS_EXCEPTION_IF_NULL(buf);
    return buf->base_offset;
  }

  void ReleaseMem(size_t base_offset, size_t size) override {
    if (is_debug_mode_) {
      return;
    }

    auto block = mem_blocks_.at(FindMemBlockIdx(base_offset));
    MS_EXCEPTION_IF_NULL(block);
    auto iter = block->mem_bufs.find(base_offset);
    if (iter == block->mem_bufs.end()) {
      MS_LOG(EXCEPTION) << "Buffer invalid for base " << base_offset;
    }
    auto buffer = iter->second;
    MS_EXCEPTION_IF_NULL(buffer);
    // If a buffer is optimized in Init, the real buffer maybe bigger than the one in use.
    if (buffer->size < size) {
      MS_LOG(EXCEPTION) << "Buffer invalid size for " << size << " in use, but " << buffer->size << " in recorded!";
    }

    // Adjust the memory buffers.
    // 1. Current buf + next idle => New Idle Buf(with current buf pointer)
    auto next_iter = iter;
    (void)next_iter++;
    if (next_iter != block->mem_bufs.end()) {
      auto next_buf = next_iter->second;
      MS_EXCEPTION_IF_NULL(next_buf);
      if (next_buf->state == State::kIdle) {
        buffer->size += next_buf->size;
        EraseMemBufFromIdleMap(next_buf);
        (void)block->mem_bufs.erase(next_iter);
      }
    }

    // 2. Previous buf idle + current buf => New Idle Buf(with previous buf pointer)
    auto prev_iter = iter;
    (void)prev_iter--;
    if (prev_iter != block->mem_bufs.end()) {
      auto prev_buf = prev_iter->second;
      MS_EXCEPTION_IF_NULL(prev_buf);
      if (prev_buf->state == State::kIdle) {
        prev_buf->size += buffer->size;
        EraseMemBufFromIdleMap(buffer);
        (void)block->mem_bufs.erase(iter);

        buffer = prev_buf;
      }
    }

    // 3. Make target buffer idle.
    buffer->state = State::kIdle;
    idle_mem_buffers_.emplace(buffer->size, buffer);
  }

  std::vector<size_t> GetMemUse() override {
    if (total_size_ <= kMemAlignSize) {
      is_whole_mem_ = true;
      return GetWholeMemUse();
    }
    return GetBlocksMemUse();
  }

  std::pair<size_t, size_t> GetIdxAndOffset(size_t offset) override {
    if (is_whole_mem_) {
      return std::make_pair(0, offset);
    }

    auto idx = FindMemBlockIdx(offset);
    const auto &block = mem_blocks_.at(idx);
    MS_EXCEPTION_IF_NULL(block);
    return std::make_pair(idx, offset - block->base_offset);
  }

  void SetMode(bool turn_debug) { is_debug_mode_ = turn_debug; }

 private:
  std::vector<size_t> GetWholeMemUse() const { return {total_size_}; }
  std::vector<size_t> GetBlocksMemUse() const {
    std::vector<size_t> blocks;
    blocks.reserve(mem_blocks_.size());
    std::transform(mem_blocks_.cbegin(), mem_blocks_.cend(), std::back_insert_iterator(blocks),
                   [](const BlockPtr &b) { return b->size; });
    return blocks;
  }

  void ShrinkMemBuffer(const BufferPtr &buffer, size_t size) {
    MS_EXCEPTION_IF_NULL(buffer);
    auto left_size = buffer->size - size;
    buffer->size = size;

    auto left_base_offset = buffer->base_offset + size;
    auto left_buf = std::make_shared<Buffer>(left_base_offset, left_size, State::kIdle);
    auto block_idx = FindMemBlockIdx(buffer->base_offset);
    (void)block_idx_map_.emplace(left_base_offset, block_idx);

    auto block = mem_blocks_.at(block_idx);
    MS_EXCEPTION_IF_NULL(block);
    block->mem_bufs.emplace(left_buf->base_offset, left_buf);
    idle_mem_buffers_.emplace(left_buf->size, left_buf);
  }

  BufferPtr FindIdleMemBufToUse(size_t size) {
    auto iter = idle_mem_buffers_.lower_bound(size);
    if (iter == idle_mem_buffers_.end()) {
      return nullptr;
    }

    auto buffer = iter->second;
    if (buffer == nullptr || buffer->state != State::kIdle) {
      MS_LOG(EXCEPTION) << "Buffer invalid!";
    }
    idle_mem_buffers_.erase(iter);

    buffer->state = State::kInUse;
    if (size > buffer->size) {
      ShrinkMemBuffer(buffer, size);
    }

    return buffer;
  }

  size_t FindMemBlockIdx(size_t offset) {
    auto iter = block_idx_map_.find(offset);
    if (iter == block_idx_map_.end()) {
      MS_LOG(EXCEPTION) << "Invalid offset " << offset;
    }
    return iter->second;
  }

  void EraseMemBufFromIdleMap(const BufferPtr &buf) {
    auto range = idle_mem_buffers_.equal_range(buf->size);
    for (auto iter = range.first; iter != range.second; ++iter) {
      auto check_buf = iter->second;
      MS_EXCEPTION_IF_NULL(check_buf);
      if (check_buf->base_offset == buf->base_offset) {
        (void)idle_mem_buffers_.erase(iter);
        return;
      }
    }
  }

  bool is_debug_mode_{false};
  size_t total_size_{0};
  // Key is buffer's size, use to find the Memory Buffer with enough size.
  std::multimap<size_t, BufferPtr> idle_mem_buffers_;
  // Key is base offset, use to find the Memory Block with the base offset.
  std::vector<BlockPtr> mem_blocks_;
  // Key is base offset, value is block id.
  std::map<size_t, size_t> block_idx_map_;
  bool is_whole_mem_{false};
};

ShapePacketKernelMod::ShapePacketKernelMod(const OrderedMap<AnfNodePtr, KernelArgs> &kernel_args_map,
                                           const ShapePacketCallback &callback)
    : IntegratedKernelMod(kernel_args_map), callback_(callback) {
  mem_mng_ = std::make_shared<DynamicMemManager>();
  shape_type_size_ = sizeof(int64_t);
}

ShapeArray ShapePacketKernelMod::QueryOutputShapes(const AnfNodePtr &kernel) const {
  return symbol_engine_->QueryShape(kernel);
}

void ShapePacketKernelMod::OptimizeMemTensor() {
  // Set mode to debug with real free memory.
  auto dynamic_mem_mng = std::dynamic_pointer_cast<DynamicMemManager>(mem_mng_);
  dynamic_mem_mng->SetMode(true);

  std::list<std::pair<session::KernelWithIndex, MemTensorPtr>> idle_tensors;
  for (auto [kernel, tensor_args] : tensor_args_map_) {
    std::vector<std::pair<size_t, MemTensorPtr>> latter_to_process;
    for (size_t output_index = 0; output_index < tensor_args.output_ids.size(); ++output_index) {
      auto output_id = tensor_args.output_ids[output_index];
      auto &output_tensor = mem_tensors_[output_id];
      auto cur_anchor = session::KernelWithIndex{kernel, output_index};
      for (auto iter = idle_tensors.begin(); iter != idle_tensors.end(); ++iter) {
        const auto &idle_kernel_anchor = iter->first;
        const auto &idle_tensor = iter->second;
        if (symbol_engine_->ShapeEqual(idle_kernel_anchor, cur_anchor)) {
          idle_tensor->IncTotalRefCnt();
          idle_tensor->SetRefCnt(output_tensor->RefCnt());
          output_tensor = idle_tensor;
          (void)idle_tensors.erase(iter);
          break;
        }
      }
      latter_to_process.emplace_back(output_index, output_tensor);
    }
    for (auto &[out_idx, tensor] : latter_to_process) {
      tensor->DecRefCnt();
      if (tensor->RefCnt() <= 0) {
        (void)idle_tensors.emplace_back(std::make_pair(kernel, out_idx), tensor);
      }
    }
  }

  dynamic_mem_mng->SetMode(false);
}

bool ShapePacketKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  auto ops_ptr = std::dynamic_pointer_cast<ops::ShapePacket>(base_operator);
  MS_EXCEPTION_IF_NULL(ops_ptr);

  symbol_engine_ = ops_ptr->get_symbol_engine();
  MS_EXCEPTION_IF_NULL(symbol_engine_);

  auto func_graph = ops_ptr->get_func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  outer_inputs_ = func_graph->parameters();

  inner_kernels_.clear();
  auto cnodes = func_graph->GetOrderedCnodes();
  for (const auto &kernel : cnodes) {
    if (!AnfUtils::IsRealKernel(kernel)) {
      continue;
    }
    if (IsPrimitiveCNode(kernel, prim::kPrimShapeCalc)) {
      auto real_output_types = AnfAlgo::GetAllOutputDeviceTypes(kernel);
      if (std::any_of(real_output_types.cbegin(), real_output_types.cend(),
                      [](const TypeId &type_id) { return type_id != TypeId::kNumberTypeInt64; })) {
        MS_LOG(EXCEPTION) << "ShapeCalc's output must be all int64, but got " << real_output_types;
      }
    }
    inner_kernels_.push_back(kernel);
  }

  // For shape calc launch support.
  if (!callback_.memcpy_async) {
    return false;
  }

  inner_output_anchors_ = common::AnfAlgo::GetAllOutputIndexByReturnTypes(func_graph->output());

  IntegratedKernelMod::Init(base_operator, inputs, outputs);

  // TODO, loss error when using it.
  // OptimizeMemTensor();

  return true;
}

bool ShapePacketKernelMod::UpdateMem(const CNodePtr &kernel, KernelArgs *args) {
  MS_EXCEPTION_IF_NULL(kernel);
  if (!IsPrimitiveCNode(kernel, prim::kPrimShapeCalc)) {
    return IntegratedKernelMod::UpdateMem(kernel, args);
  }

  auto iter = tensor_args_map_.find(kernel);
  if (iter == tensor_args_map_.end()) {
    MS_LOG(ERROR) << "Cannot find element for " << kernel->fullname_with_scope() << "(" << kernel
                  << ") in ShapePacketKernel!";
    return false;
  }
  auto &tensor_args = iter->second;
  auto cur_outputs = QueryOutputShapes(kernel);
  std::vector<MemTensorPtr> latter_to_process;
  for (size_t i = 0; i < cur_outputs.size(); ++i) {
    auto &output_tensor = mem_tensors_[tensor_args.output_ids[i]];
    auto tensor_size = cur_outputs[i].empty() ? shape_type_size_
                                              : std::accumulate(cur_outputs[i].begin(), cur_outputs[i].end(),
                                                                shape_type_size_, std::multiplies<size_t>());
    output_tensor->set_size(tensor_size);
    if (output_tensor->type() == MemType::kInnerWorkspace) {
      output_tensor->set_offset(mem_mng_->AllocMem(tensor_size));
    }
    latter_to_process.push_back(output_tensor);
  }

  for (auto &tensor : latter_to_process) {
    tensor->DecRefCnt();
  }
  return true;
}

bool ShapePacketKernelMod::ShapeCalcAsyncMemSet(const AnfNodePtr &kernel, const std::vector<AddressPtr> &output_addrs,
                                                void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(kernel);
  auto calc_res = symbol_engine_->QueryValue(kernel);
  if (calc_res.size() != output_addrs.size()) {
    MS_LOG(ERROR) << "Result size of shape calculation(" << calc_res.size() << ") is not match with node's output size("
                  << output_addrs.size() << ") for " << kernel->fullname_with_scope();
    return false;
  }

  for (size_t i = 0; i < output_addrs.size(); ++i) {
    auto res = callback_.memcpy_async(output_addrs[i]->addr, calc_res[i].data(), output_addrs[i]->size, stream_ptr);
    if (!res) {
      MS_LOG(ERROR) << "Launch " << kernel->fullname_with_scope() << " failed!";
      return false;
    }
  }

  return true;
}

bool ShapePacketKernelMod::LaunchInnerKernel(const AnfNodePtr &kernel, const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &workspaces,
                                             const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr) {
  if (!IsPrimitiveCNode(kernel, prim::kPrimShapeCalc)) {
    return IntegratedKernelMod::LaunchInnerKernel(kernel, inputs, workspaces, outputs, stream_ptr);
  }

  auto res = GetLaunchArgs(kernel, inputs, workspaces, outputs);
  if (!res.has_value()) {
    return false;
  }
  auto launch_args = res.value();
  const auto &output_addr = std::get<2>(launch_args);
  return ShapeCalcAsyncMemSet(kernel, output_addr, stream_ptr);
}
}  // namespace kernel
}  // namespace mindspore
