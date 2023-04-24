/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include "include/backend/mem_reuse/mem_dynamic_allocator.h"
#include <string>
#include <algorithm>
#include <numeric>
#include <ostream>
#include <utility>
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/convert_utils_base.h"
#include <cuda_runtime.h>

namespace mindspore {
namespace device {
static const char kPersistentParamMem[] = "Persistent mem";
static const char kCommonMem[] = "Common mem";
constexpr size_t kGBToByte = 1024 << 20;
// The smallest memory request size, if it is smaller than this size, the device memory request may fail
// Set experience value to 10M
const size_t kMinimumAllocMem = 10 << 20;

constexpr size_t kMinBlockSize = 512;        // all sizes are rounded to at least 512 bytes
constexpr size_t kSmallSize = 1048576;       // largest "small" allocation is 1 MiB
constexpr size_t kSmallBuffer = 2097152;     // "small" allocations are packed in 2 MiB blocks
constexpr size_t kLargeBuffer = 20971520;    // "large" allocations may be packed in 20 MiB blocks
constexpr size_t kMinLargeAlloc = 10485760;  // allocations between 1 and 10 MiB may use kLargeBuffer
constexpr size_t kRoundLarge = 2097152;      // round up large allocations to 2 MiB
constexpr size_t kRoundUpPowerOfTwoIntervals = 16;
constexpr size_t kPersistentBuffer = 536870912;  // "large" allocations may be packed in 512 MiB blocks

thread_local AllocatorDebugInfo DynamicMemAllocatorDebugInfo::debug_info_;

static const std::map<DynamicMemBufStatus, std::string> kBufStatusString = {
  {DynamicMemBufStatus::kMemBufIdle, "idle"},
  {DynamicMemBufStatus::kMemBufUsed, "used"},
};

static const std::map<AllocatorType, std::string> kAllocatorTypeString = {
  {AllocatorType::kWeight, "weight"},
  {AllocatorType::kConstantValue, "constant value"},
  {AllocatorType::kKernelOutput, "kernel output"},
  {AllocatorType::kOther, "other"},
};

DynamicMemPoolBestFit::~DynamicMemPoolBestFit() {
  persistent_mem_->clear();
  common_mem_->clear();
}

BlockPool &DynamicMemPoolBestFit::get_pool(size_t size, bool is_persistent) {
  if (is_persistent) {
    return persistent_blocks;
  }
  if (size <= kSmallSize) {
    return small_blocks;
  } else {
    return large_blocks;
  }
}

bool DynamicMemPoolBestFit::get_free_block(AllocParams &p) {
  BlockPool &pool = *p.pool;
  /*
  if (C10_UNLIKELY(set_fraction && CachingAllocatorConfig::garbage_collection_threshold() > 0.0)) {
    // Track block reuse interval only when garbage collection is enabled.
    for (auto &b : pool.blocks) {
      ++b->gc_count;
    }
  }*/

  auto it = pool.blocks.lower_bound(&p.search_key);
  if (it == pool.blocks.end()) {
    return false;
  }

  /*
  // Do not return an oversized block for a large request
  if ((p.size() < CachingAllocatorConfig::max_split_size()) &&
      ((*it)->size >= CachingAllocatorConfig::max_split_size()))
    return false;
  // Allow oversized block size to be rounded up but within a limit
  if ((p.size() >= CachingAllocatorConfig::max_split_size()) && ((*it)->size >= p.size() + kLargeBuffer)) return false;

  */
  p.block = *it;
  (*it)->gc_count = 0;  // Denote this block has been used
  pool.blocks.erase(it);
  return true;
}

bool DynamicMemPoolBestFit::release_available_cached_blocks(const AllocParams &p) {
  /*
  if (CachingAllocatorConfig::max_split_size() == std::numeric_limits<size_t>::max()) return false;*/
  BlockPool &pool = *p.pool;

  // because of std::unique_ptr, block cannot be trivially copied
  Block key(p.search_key.device, p.search_key.size, p.search_key.pool, p.search_key.ptr);
  /*
  key.size =
    (key.size < CachingAllocatorConfig::max_split_size()) ? CachingAllocatorConfig::max_split_size() : key.size;*/
  auto it = pool.blocks.lower_bound(&key);
  if (it == pool.blocks.end()) {
    // No single block is large enough; free multiple oversize blocks,
    // starting with the largest
    if (it == pool.blocks.begin()) return false;
    size_t totalReleased = 0;
    --it;  // Back up one item.  Now on the largest block for the correct
           /*
    while ((totalReleased < key.size) && ((*it)->size >= CachingAllocatorConfig::max_split_size())) {
            */
    while ((totalReleased < key.size)) {
      auto cur = it;
      totalReleased += (*it)->size;
      if (it != pool.blocks.begin()) {
        --it;
        release_block(*cur);
      } else {
        release_block(*cur);
        break;
      }
    }
    if (totalReleased < key.size) return false;
  } else {
    release_block(*it);
  }
  return true;
}

bool DynamicMemPoolBestFit::release_cached_blocks() {
  // Free all non-split cached blocks to system allocator
  release_blocks(large_blocks);
  release_blocks(small_blocks);

  return true;
}

void DynamicMemPoolBestFit::release_block(Block *block) {
  auto ret = FreeDeviceMem((void *)block->ptr);
  if (ret != cudaSuccess) {
    MS_LOG(ERROR) << "cudaFree failed, ret:" << static_cast<int>(ret);
    return;
  }

  auto *pool = block->pool;
  pool->blocks.erase(block);
  delete block;
}

void DynamicMemPoolBestFit::release_blocks(BlockPool &pool) {
  // Frees all non-split blocks
  auto it = pool.blocks.begin();
  while (it != pool.blocks.end()) {
    Block *block = *it;
    ++it;
    if (!block->prev && !block->next) {
      release_block(block);
    }
  }
}

bool DynamicMemPoolBestFit::alloc_block(AllocParams &p, bool isRetry) {
  // Defensively checks for preexisting CUDA error state.
  size_t size = p.alloc_size;
  DeviceMemPtr device_addr = nullptr;
  auto real_alloc_size = AllocDeviceMem(p.alloc_size, &device_addr);
  if (real_alloc_size < p.size()) {
    MS_LOG(WARNING) << "Memory not enough: alloc size[" << real_alloc_size << "] is smaller than required size[" << size
                    << "].";
    return false;
  }
  p.block = new Block(p.device(), size, p.pool, (char *)device_addr);

  // p.block came from new, not cudaMalloc. It should not be nullptr here.
  MS_EXCEPTION_IF_NULL(p.block);
  MS_EXCEPTION_IF_NULL(p.block->ptr);

  return true;
}

bool DynamicMemPoolBestFit::should_split(const Block *block, size_t size) {
  size_t remaining = block->size - size;
  if (block->pool->is_persistent) {
    return remaining >= kMinBlockSize;
  }
  if (block->pool->is_small) {
    return remaining >= kMinBlockSize;
  } else {
    // return (size < CachingAllocatorConfig::max_split_size()) && (remaining > kSmallSize);
    return (remaining > kSmallSize);
  }
}

static size_t get_allocation_size(size_t size, bool from_persistent_mem) {
  if (from_persistent_mem) {
    return kPersistentBuffer;
  }

  if (size <= kSmallSize) {
    return kSmallBuffer;
  } else if (size < kMinLargeAlloc) {
    return kLargeBuffer;
  } else {
    return kRoundLarge * ((size + kRoundLarge - 1) / kRoundLarge);
  }
}

DeviceMemPtr DynamicMemPoolBestFit::AllocTensorMem(size_t size, bool from_persistent_mem) {
  size_t align_size = AlignMemorySize(size);
#ifdef __APPLE__
  std::lock_guard<SpinLock> spin_lock(spin_lock_);
#else
  std::lock_guard<std::mutex> locker(mutex_);
#endif
  auto &pool = get_pool(align_size, from_persistent_mem);
  const size_t alloc_size = get_allocation_size(align_size, from_persistent_mem);
  auto device = 0;
  AllocParams params(device, align_size, &pool, alloc_size);

  bool block_found = get_free_block(params);
  if (!block_found) {
    // TODO garbage collection
    block_found = alloc_block(params, false)
                  // Free enough available cached blocks to satisfy alloc and retry
                  // alloc.
                  || (release_available_cached_blocks(params) && alloc_block(params, false))
                  // Free all non-split cached blocks and retry alloc.
                  || (release_cached_blocks() && alloc_block(params, true));
  }

  if (!block_found) {
    MS_LOG(EXCEPTION) << "OOM";
  }

  Block *block = params.block;
  Block *remaining = nullptr;

  // const bool already_split = block->is_split();
  if (should_split(block, align_size)) {
    remaining = block;

    auto device = 0;

    block = new Block(device, align_size, &pool, block->ptr);
    block->prev = remaining->prev;
    if (block->prev) {
      block->prev->next = block;
    }
    block->next = remaining;

    remaining->prev = block;
    remaining->ptr = static_cast<char *>(remaining->ptr) + align_size;
    remaining->size -= align_size;
    (void)pool.blocks.insert(remaining).second;
  }

  block->allocated = true;
  block->requested_size = size;
  allocated_blocks[block->ptr] = block;
  return block->ptr;
  /*
    // Find the idle memory buf by tensor size, if not find, then add new memory block and memory buf.
    DeviceMemPtr device_addr = FindIdleMemBuf(align_size, from_persistent_mem);
    if (!device_addr) {
      device_addr = AddMemBlockAndMemBuf(align_size, from_persistent_mem);
    }

    // Alloc memory failed and dump the info.
    if (!device_addr) {
      DumpDynamicMemPoolDebugInfo();
      DumpDynamicMemPoolStateInfo();
    }

    MS_LOG(DEBUG) << "Alloc memory details, name:" << DynamicMemAllocatorDebugInfo::GetDebugInfo().name_
                  << ", address:" << device_addr << ", size:" << size << "B, total allocated mem:" <<
    TotalMemStatistics()
                  << "B, peak used mem:" << UsedMemPeakStatistics() << "B, in used mem:" << TotalUsedMemStatistics()
                  << "B, total idle mem:" << (TotalMemStatistics() - TotalUsedMemStatistics()) << "B.";
  return device_addr;
  */
}

std::vector<DeviceMemPtr> DynamicMemPoolBestFit::AllocContinuousTensorMem(const std::vector<size_t> &size_list) {
  std::vector<DeviceMemPtr> device_addr_list;
  size_t total_size = std::accumulate(size_list.begin(), size_list.end(), IntToSize(0));
  // Pre-alloc the one whole piece memory.
  auto device_addr = AllocTensorMem(total_size, false);
  if (!device_addr) {
    return device_addr_list;
  }
#ifdef __APPLE__
  std::lock_guard<SpinLock> spin_lock(spin_lock_);
#else
  std::lock_guard<std::mutex> locker(mutex_);
#endif
  // Remove the pre-alloc memory.
  auto mem_block = FindMemBlock(device_addr, common_mem_);
  if (mem_block == nullptr) {
    mem_block = FindMemBlock(device_addr, persistent_mem_);
  }
  MS_EXCEPTION_IF_NULL(mem_block);
  const auto &iter = mem_block->block_all_mem_buf_map_.find(device_addr);
  if (iter == mem_block->block_all_mem_buf_map_.end()) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "Can't find the device address[" << device_addr << "].";
  }
  auto mem_buf = iter->second;
  MS_EXCEPTION_IF_NULL(mem_buf);
  if (mem_buf->size_ < total_size) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "The size of membuf is less than total_size.";
  }
  auto rest_size = mem_buf->size_ - total_size;
  (void)mem_block->block_all_mem_buf_map_.erase(iter);
  // Split the pre-alloc memory into continuous memory by the size list.
  DynamicMemBufPtr continuous_mem_buf;
  auto buf_addr = device_addr;
  for (size_t i : size_list) {
    continuous_mem_buf = std::make_shared<DynamicMemBuf>(buf_addr, DynamicMemBufStatus::kMemBufUsed, i,
                                                         DynamicMemAllocatorDebugInfo::GetDebugInfo().name_,
                                                         DynamicMemAllocatorDebugInfo::GetDebugInfo().type_);
    MS_EXCEPTION_IF_NULL(continuous_mem_buf);
    (void)mem_block->block_all_mem_buf_map_.emplace(buf_addr, continuous_mem_buf);
    device_addr_list.emplace_back(buf_addr);
    buf_addr = AddressOffset(buf_addr, i);
  }
  // Update the size of the last memory buf.
  continuous_mem_buf->size_ += rest_size;
  return device_addr_list;
}

size_t DynamicMemPoolBestFit::AlignMemorySize(size_t size) const {
  if (size == 0) {
    return kDynamicMemAlignSize;
  }
  return ((size + kDynamicMemAlignSize - 1) / kDynamicMemAlignSize) * kDynamicMemAlignSize;
}

DeviceMemPtr DynamicMemPoolBestFit::FindIdleMemBuf(size_t size, bool from_persistent_mem) {
  auto mem_mng = common_mem_;
  if (from_persistent_mem) {
    mem_mng = persistent_mem_;
  }
  MS_EXCEPTION_IF_NULL(mem_mng);
  const auto &iter = mem_mng->idle_mem_buf_map_.lower_bound(size);
  if (iter != mem_mng->idle_mem_buf_map_.end()) {
    auto mem_buf = iter->second;
    MS_EXCEPTION_IF_NULL(mem_buf);
    if (mem_buf->status_ != DynamicMemBufStatus::kMemBufIdle) {
      DumpDynamicMemPoolDebugInfo();
      MS_LOG(EXCEPTION) << "Find the mem_buf is not idle, alloc_size[" << size << "] mem_buf_size[" << mem_buf->size_
                        << "] mem_buf_address[" << mem_buf->device_addr_ << "].";
    }
    mem_buf->status_ = DynamicMemBufStatus::kMemBufUsed;
    mem_buf->allocator_name_ = DynamicMemAllocatorDebugInfo::GetDebugInfo().name_;
    mem_buf->allocator_type_ = DynamicMemAllocatorDebugInfo::GetDebugInfo().type_;
    // Remove map of old idle memory buf
    (void)mem_mng->idle_mem_buf_map_.erase(iter);
    // Divide memory buf
    if (IsSplit(size, mem_buf->size_)) {
      SplitMemBuf(size, mem_buf, mem_mng);
    }
    // Memory statistics
    mem_mng->mps_.total_used_mem_size_ += mem_buf->size_;
    if (mem_mng->mps_.total_used_mem_size_ > mem_mng->mps_.used_mem_peak_size_) {
      mem_mng->mps_.used_mem_peak_size_ = mem_mng->mps_.total_used_mem_size_;
    }
    return mem_buf->device_addr_;
  }
  return nullptr;
}

size_t DynamicMemPoolBestFit::MemAllocUnitSize(bool from_persistent_mem) const {
  return from_persistent_mem ? persistent_mem_->unit_size_ : common_mem_->unit_size_;
}

void DynamicMemPoolBestFit::SetMemAllocUintSize(size_t common_size, size_t persist_size) {
  persistent_mem_->unit_size_ = persist_size;
  common_mem_->unit_size_ = common_size;
  config_unit_size_ = common_size;
  MS_LOG(INFO) << "Set mem alloc unit size, common " << common_size << " persistent " << persist_size;
}

void DynamicMemPoolBestFit::SetMemPoolBlockSize(size_t available_device_mem_size) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  float mem_block_size = ms_context->get_param<float>(MS_CTX_MEMPOOL_BLOCK_SIZE);
  if (mem_block_size == kDefaultMempoolBlockSize) {
    return;
  }

  size_t config_size = FloatToSize(mem_block_size * kGBToByte);
  if (config_size > available_device_mem_size) {
    MS_LOG(WARNING) << "Memory pool block size " << config_size << " is bigger than currently available maximum memory "
                    << available_device_mem_size << ", and the actual effective value will be "
                    << available_device_mem_size;
  }
  // Reserve 1G for persistent_mem
  if (available_device_mem_size > kGBToByte) {
    available_device_mem_size -= kGBToByte;
  }
  size_t real_block_size = std::min(config_size, available_device_mem_size);
  SetMemAllocUintSize(real_block_size);
}

DeviceMemPtr DynamicMemPoolBestFit::AddMemBlockAndMemBuf(size_t size, bool from_persistent_mem) {
  // Persistent mem is not enough, find from common
  if (from_persistent_mem && !persistent_mem_->mem_block_list_.empty()) {
    auto mem_addr = FindIdleMemBuf(size, false);
    if (mem_addr != nullptr) {
      return mem_addr;
    }
    from_persistent_mem = false;
  }
  size_t alloc_mem_size = CalMemBlockAllocSize(size, from_persistent_mem);
  if (alloc_mem_size == 0) {
    MS_LOG(DEBUG) << "Try to find in other mem";
    auto mem_addr = FindIdleMemBuf(size, !from_persistent_mem);
    if (mem_addr != nullptr) {
      return mem_addr;
    }
    return nullptr;
  }
  // Add new memory block
  DeviceMemPtr device_addr = nullptr;
  auto real_alloc_size = AllocDeviceMem(alloc_mem_size, &device_addr);
  if (real_alloc_size < size) {
    MS_LOG(WARNING) << "Memory not enough: alloc size[" << real_alloc_size << "] is smaller than required size[" << size
                    << "].";
    return nullptr;
  }
  // If unit_size is changed by other function(not context), change unit_size back
  MS_EXCEPTION_IF_NULL(common_mem_);
  common_mem_->unit_size_ = config_unit_size_;

  auto mem_mng = common_mem_;
  if (from_persistent_mem) {
    mem_mng = persistent_mem_;
  }
  MS_EXCEPTION_IF_NULL(mem_mng);
  auto mem_block = std::make_shared<DynamicMemBlock>(device_addr, real_alloc_size);
  MS_EXCEPTION_IF_NULL(mem_block);
  const auto &iter =
    std::upper_bound(mem_mng->mem_block_list_.begin(), mem_mng->mem_block_list_.end(), device_addr, CmpMemBlock);
  (void)mem_mng->mem_block_list_.insert(iter, mem_block);
  // Add new memory buf
  auto mem_buf = std::make_shared<DynamicMemBuf>(device_addr, DynamicMemBufStatus::kMemBufUsed, real_alloc_size,
                                                 DynamicMemAllocatorDebugInfo::GetDebugInfo().name_,
                                                 DynamicMemAllocatorDebugInfo::GetDebugInfo().type_);
  MS_EXCEPTION_IF_NULL(mem_buf);
  // Add map of new memory buf in the block
  (void)mem_block->block_all_mem_buf_map_.emplace(device_addr, mem_buf);
  // Split memory buf
  if (IsSplit(size, mem_buf->size_)) {
    SplitMemBuf(size, mem_buf, mem_mng);
  }
  // Memory statistics
  mem_mng->mps_.total_mem_size_ += real_alloc_size;
  mem_mng->mps_.total_used_mem_size_ += mem_buf->size_;
  if (mem_mng->mps_.total_used_mem_size_ > mem_mng->mps_.used_mem_peak_size_) {
    mem_mng->mps_.used_mem_peak_size_ = mem_mng->mps_.total_used_mem_size_;
  }
  return mem_buf->device_addr_;
}

size_t DynamicMemPoolBestFit::CalMemBlockAllocSize(size_t size, bool from_persistent_mem) {
  auto device_free_mem_size = free_mem_size();
  if (device_free_mem_size < size) {
    MS_LOG(WARNING) << "Memory not enough: current free memory size[" << device_free_mem_size
                    << "] is smaller than required size[" << size << "].";
    return 0;
  }
  // The memory of the device is too small, which may cause the new application to fail.
  if (device_free_mem_size < kMinimumAllocMem) {
    MS_LOG(WARNING) << "Device memory size [" << device_free_mem_size << "] is smaller than minimum alloc size ["
                    << kMinimumAllocMem << "].";
    return 0;
  }
  auto alloc_mem_size = MemAllocUnitSize(from_persistent_mem);
  // Growing at twice of alloc size
  constexpr size_t kDouble = 2;
  while (alloc_mem_size < size) {
    alloc_mem_size = alloc_mem_size * kDouble;
  }
  alloc_mem_size = std::min(alloc_mem_size, device_free_mem_size);
  return alloc_mem_size;
}

bool DynamicMemPoolBestFit::IsSplit(size_t tensor_size, size_t mem_buf_size) const {
  return mem_buf_size - tensor_size >= kDynamicMemAlignSize;
}

void DynamicMemPoolBestFit::SplitMemBuf(size_t size, const DynamicMemBufPtr &mem_buf,
                                        const MemStatusManagerPtr &mem_mng) {
  MS_EXCEPTION_IF_NULL(mem_buf);
  MS_EXCEPTION_IF_NULL(mem_mng);
  const auto &mem_block = FindMemBlock(mem_buf->device_addr_, mem_mng);
  MS_EXCEPTION_IF_NULL(mem_block);
  // Divide new memory buf
  if (mem_buf->size_ < size) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "The size of membuf is less than size.";
  }
  size_t newbuf_size = mem_buf->size_ - size;
  mem_buf->size_ = size;
  DeviceMemPtr newbuf_addr = AddressOffset(mem_buf->device_addr_, size);
  auto new_mem_buf = std::make_shared<DynamicMemBuf>(newbuf_addr, DynamicMemBufStatus::kMemBufIdle, newbuf_size);
  // Add map of new memory buf in the block
  (void)mem_block->block_all_mem_buf_map_.emplace(newbuf_addr, new_mem_buf);
  // Add map of new idle memory buf
  (void)mem_mng->idle_mem_buf_map_.emplace(newbuf_size, new_mem_buf);
}

bool DynamicMemPoolBestFit::CmpMemBlock(const DeviceMemPtr &device_addr, const DynamicMemBlockPtr &mem_block) {
  MS_EXCEPTION_IF_NULL(device_addr);
  MS_EXCEPTION_IF_NULL(mem_block);
  return device_addr < mem_block->device_addr();
}

DynamicMemBlockPtr DynamicMemPoolBestFit::FindMemBlock(const DeviceMemPtr &device_addr,
                                                       const MemStatusManagerPtr &mem_mng) const {
  MS_EXCEPTION_IF_NULL(device_addr);
  MS_EXCEPTION_IF_NULL(mem_mng);
  auto &&iter =
    std::upper_bound(mem_mng->mem_block_list_.begin(), mem_mng->mem_block_list_.end(), device_addr, CmpMemBlock);
  if (iter != mem_mng->mem_block_list_.begin()) {
    return *(--iter);
  }
  return nullptr;
}

size_t try_merge_blocks(Block *dst, Block *src, BlockPool &pool) {
  if (!src || src->allocated) {
    return 0;
  }

  if (!dst->is_split() || !src->is_split()) {
    MS_LOG(EXCEPTION) << "dst and src split";
  }

  if (dst->prev == src) {  // [src dst]
    dst->ptr = src->ptr;
    dst->prev = src->prev;
    if (dst->prev) {
      dst->prev->next = dst;
    }
  } else {  // [dest src]
    dst->next = src->next;
    if (dst->next) {
      dst->next->prev = dst;
    }
  }
  const size_t subsumed_size = src->size;
  dst->size += subsumed_size;
  auto erased = pool.blocks.erase(src);
  if (erased != 1) {
    MS_LOG(EXCEPTION) << "erased " << erased;
  }
  delete src;

  return subsumed_size;
}

void free_block(Block *block) {
  if (!block->allocated) {
    MS_LOG(EXCEPTION) << " block is not allocated";
  }
  block->allocated = false;

  // size_t original_block_size = block->size;
  // size_t requested_size = block->requested_size;

  auto &pool = *block->pool;
  int64_t net_change_inactive_split_blocks = 0;
  int64_t net_change_inactive_split_size = 0;

  const std::array<Block *, 2> merge_candidates = {block->prev, block->next};
  for (Block *merge_candidate : merge_candidates) {
    const int64_t subsumed_size = try_merge_blocks(block, merge_candidate, pool);
    if (subsumed_size > 0) {
      net_change_inactive_split_blocks -= 1;
      net_change_inactive_split_size -= subsumed_size;
    }
  }

  // Makes sure the Block* isn't already present in the pool we're freeing it
  // back into.
  bool inserted = pool.blocks.insert(block).second;
  if (!inserted) {
    MS_LOG(EXCEPTION) << " block insert failed";
  }

  if (block->is_split()) {
    net_change_inactive_split_blocks += 1;
    net_change_inactive_split_size += block->size;
  }
}

Block *DynamicMemPoolBestFit::get_allocated_block(void *ptr, bool remove) {
  auto it = allocated_blocks.find(ptr);
  if (it == allocated_blocks.end()) {
    return nullptr;
  }
  Block *block = it->second;
  if (remove) {
    allocated_blocks.erase(it);
  }
  return block;
}

void DynamicMemPoolBestFit::FreeTensorMem(const DeviceMemPtr &device_addr) {
  MS_EXCEPTION_IF_NULL(device_addr);
#ifdef __APPLE__
  std::lock_guard<SpinLock> spin_lock(spin_lock_);
#else
  std::lock_guard<std::mutex> locker(mutex_);
#endif
  Block *block = get_allocated_block(device_addr, true /* remove */);
  if (block == nullptr) {
    MS_LOG(EXCEPTION) << "not found " << device_addr;
  }

  free_block(block);
  /*
    auto fn = [this](const MemStatusManagerPtr &mem_mng, const DeviceMemPtr &device_addr) -> DynamicMemBlockPtr {
      auto mem_block = FindMemBlock(device_addr, mem_mng);
      if (mem_block != nullptr) {
        const auto &iter = mem_block->block_all_mem_buf_map_.find(device_addr);
        if (iter != mem_block->block_all_mem_buf_map_.end()) {
          return mem_block;
        }
      }
      return nullptr;
    };
    auto mem_block = fn(common_mem_, device_addr);
    if (mem_block == nullptr) {
      mem_block = fn(persistent_mem_, device_addr);
      if (mem_block == nullptr) {
        // Maybe destroy the memory pool first, then destroy the address, so this is normal case.
        MS_LOG(DEBUG) << "Can't find the mem_block of the device address[" << device_addr << "].";
        return;
      }
      CombineMemBuf(mem_block, device_addr, persistent_mem_);
    } else {
      CombineMemBuf(mem_block, device_addr, common_mem_);
    }

    MS_LOG(DEBUG) << "Free memory details, name:" << DynamicMemAllocatorDebugInfo::GetDebugInfo().name_
                  << ", address:" << device_addr << ", total allocated mem:" << TotalMemStatistics()
                  << "B, peak used mem:" << UsedMemPeakStatistics() << "B, in used mem:" << TotalUsedMemStatistics()
                  << "B, total idle mem:" << (TotalMemStatistics() - TotalUsedMemStatistics()) << "B.";
                  */
}

void DynamicMemPoolBestFit::DumpMemPool() {
  for (auto tmp : allocated_blocks) {
    MS_EXCEPTION_IF_NULL(tmp.second);
    std::string pool_type;
    if (tmp.second->pool == &large_blocks) {
      pool_type = "large";
    }
    if (tmp.second->pool == &persistent_blocks) {
      pool_type = "persistent";
    }
    if (tmp.second->pool == &small_blocks) {
      pool_type = "small";
    }
    MS_LOG(ERROR) << "Dump allocated_blocks:" << tmp.first << " size:" << tmp.second->size
                  << " pool_type:" << pool_type;
  }

  for (auto tmp : persistent_blocks.blocks) {
    MS_EXCEPTION_IF_NULL(tmp);
    MS_LOG(ERROR) << "Dump pool persistent_blocks:" << tmp->ptr << " size:" << tmp->size;
  }

  for (auto tmp : large_blocks.blocks) {
    MS_EXCEPTION_IF_NULL(tmp);
    MS_LOG(ERROR) << "Dump pool persistent_blocks:" << tmp->ptr << " size:" << tmp->size;
  }

  for (auto tmp : small_blocks.blocks) {
    MS_EXCEPTION_IF_NULL(tmp);
    MS_LOG(ERROR) << "Dump pool persistent_blocks:" << tmp->ptr << " size:" << tmp->size;
  }
}

void DynamicMemPoolBestFit::CombineMemBuf(const DynamicMemBlockPtr &mem_block, const DeviceMemPtr &device_addr,
                                          const MemStatusManagerPtr &mem_mng) {
  MS_EXCEPTION_IF_NULL(mem_block);
  MS_EXCEPTION_IF_NULL(device_addr);
  MS_EXCEPTION_IF_NULL(mem_mng);
  const auto &iter = mem_block->block_all_mem_buf_map_.find(device_addr);
  if (iter == mem_block->block_all_mem_buf_map_.end()) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "Can't find the device address[" << device_addr << "].";
  }
  auto mem_buf = iter->second;
  MS_EXCEPTION_IF_NULL(mem_buf);
  if (mem_buf->status_ != DynamicMemBufStatus::kMemBufUsed) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "Find the mem_buf is not used, mem_buf_address[" << mem_buf->device_addr_ << "].";
  }
  mem_buf->status_ = DynamicMemBufStatus::kMemBufIdle;
  if (mem_mng->mps_.total_used_mem_size_ < mem_buf->size_) {
    DumpDynamicMemPoolDebugInfo();
    MS_LOG(EXCEPTION) << "The total used mem size is less than the size of membuf.";
  }
  mem_mng->mps_.total_used_mem_size_ -= mem_buf->size_;
  // Combine backward(combine the next_mem_buf to mem_buf)
  auto next_iter = iter;
  (void)next_iter++;
  if (next_iter != mem_block->block_all_mem_buf_map_.end()) {
    auto next_mem_buf = next_iter->second;
    MS_EXCEPTION_IF_NULL(next_mem_buf);
    if (next_mem_buf->status_ == DynamicMemBufStatus::kMemBufIdle) {
      mem_buf->size_ += next_mem_buf->size_;
      EraseIdleMemBuf(next_mem_buf->size_, next_mem_buf->device_addr_, mem_mng);
      (void)mem_block->block_all_mem_buf_map_.erase(next_iter);
    }
  }
  // Combine forward(combine the mem_buf to prev_mem_buf)
  bool forward_combine = false;
  DynamicMemBufPtr prev_mem_buf;
  if (iter != mem_block->block_all_mem_buf_map_.begin()) {
    auto prev_iter = iter;
    (void)prev_iter--;
    prev_mem_buf = prev_iter->second;
    MS_EXCEPTION_IF_NULL(prev_mem_buf);
    if (prev_mem_buf->status_ == DynamicMemBufStatus::kMemBufIdle) {
      EraseIdleMemBuf(prev_mem_buf->size_, prev_mem_buf->device_addr_, mem_mng);
      prev_mem_buf->size_ += mem_buf->size_;
      (void)mem_block->block_all_mem_buf_map_.erase(iter);
      forward_combine = true;
    }
  }
  // Add map of new idle memory
  if (forward_combine) {
    (void)mem_mng->idle_mem_buf_map_.emplace(prev_mem_buf->size_, prev_mem_buf);
  } else {
    (void)mem_mng->idle_mem_buf_map_.emplace(mem_buf->size_, mem_buf);
  }
}

void DynamicMemPoolBestFit::EraseIdleMemBuf(size_t size, const DeviceMemPtr &device_addr,
                                            const MemStatusManagerPtr &mem_mng) const {
  MS_EXCEPTION_IF_NULL(device_addr);
  auto &&iter = mem_mng->idle_mem_buf_map_.equal_range(size);
  while (iter.first != iter.second) {
    MS_EXCEPTION_IF_NULL(iter.first->second);
    // Remove map of the idle memory buf by size and device address
    if (iter.first->second->device_addr_ == device_addr) {
      (void)mem_mng->idle_mem_buf_map_.erase(iter.first);
      return;
    }
    (void)iter.first++;
  }
  MS_LOG(ERROR) << "Can't find the size[" << size << "] and device address[" << device_addr << "] in the idle mem_buf.";
}

void DynamicMemPoolBestFit::ReleaseDeviceRes() {
#ifdef __APPLE__
  std::lock_guard<SpinLock> spin_lock(spin_lock_);
#else
  std::lock_guard<std::mutex> locker(mutex_);
#endif
  DumpDynamicMemPoolStateInfo();

  auto fn = [this](const MemStatusManagerPtr &mem_mng) {
    MS_EXCEPTION_IF_NULL(mem_mng);
    for (auto &iter : mem_mng->mem_block_list_) {
      MS_EXCEPTION_IF_NULL(iter);
      auto &device_addr = iter->device_addr_base_;
      if (device_addr != nullptr) {
        if (!FreeDeviceMem(device_addr)) {
          MS_LOG(ERROR) << "Free device memory[" << device_addr << "] error.";
        }
        device_addr = nullptr;
      }
    }
    mem_mng->mem_block_list_.clear();
    mem_mng->idle_mem_buf_map_.clear();
  };
  fn(common_mem_);
  fn(persistent_mem_);
}

void DynamicMemPoolBestFit::DumpDynamicMemPoolStateInfo() {
  size_t total_used_size_list[kAllocatorTypeNum] = {0};
  auto fn = [&](const MemStatusManagerPtr &mem_mng, const std::string &mem_type) {
    MS_EXCEPTION_IF_NULL(mem_mng);
    if (mem_mng->mem_block_list_.empty()) {
      return;
    }

    std::ostringstream buf;
    for (size_t i = 0; i < mem_mng->mem_block_list_.size(); ++i) {
      size_t mem_block_used_size = 0;
      MS_EXCEPTION_IF_NULL(mem_mng->mem_block_list_[i]);
      for (auto mb = mem_mng->mem_block_list_[i]->block_all_mem_buf_map_.begin();
           mb != mem_mng->mem_block_list_[i]->block_all_mem_buf_map_.end(); ++mb) {
        if (mb->second->status_ == DynamicMemBufStatus::kMemBufUsed) {
          mem_block_used_size += mb->second->size_;
          MS_EXCEPTION_IF_CHECK_FAIL((static_cast<int>(mb->second->allocator_type_) < kAllocatorTypeNum),
                                     "Allocator type is out of range.");
          total_used_size_list[static_cast<int>(mb->second->allocator_type_)] += mb->second->size_;
        }
      }
      buf << ", block[" << i << "] block size:" << mem_mng->mem_block_list_[i]->mem_block_size_ / kMBToByte
          << "M idle size:" << (mem_mng->mem_block_list_[i]->mem_block_size_ - mem_block_used_size) / kMBToByte << "M";
    }

    // Dump all the memory buf info
    MS_LOG(INFO) << mem_type << " pool info: Total allocated mem:" << mem_mng->mps_.total_mem_size_ / kMBToByte
                 << "M, peak used mem:" << mem_mng->mps_.used_mem_peak_size_ / kMBToByte
                 << "M, in used mem:" << mem_mng->mps_.total_used_mem_size_ / kMBToByte << "M, total idle mem:"
                 << (mem_mng->mps_.total_mem_size_ - mem_mng->mps_.total_used_mem_size_) / kMBToByte
                 << "M. Block unit size:" << mem_mng->unit_size_ / kMBToByte
                 << "M, block counts:" << mem_mng->mem_block_list_.size() << buf.str();
  };

  fn(common_mem_, std::string(kCommonMem));
  fn(persistent_mem_, std::string(kPersistentParamMem));
  MS_LOG(INFO) << "The dynamic memory pool total allocated mem:" << TotalMemStatistics() / kMBToByte
               << "M, peak used mem:" << UsedMemPeakStatistics() / kMBToByte
               << "M, in used mem:" << TotalUsedMemStatistics() / kMBToByte
               << "M, total idle mem:" << (TotalMemStatistics() - TotalUsedMemStatistics()) / kMBToByte
               << "M. Weight used size:" << total_used_size_list[static_cast<int>(AllocatorType::kWeight)] / kMBToByte
               << "M, constant value used size:"
               << total_used_size_list[static_cast<int>(AllocatorType::kConstantValue)] / kMBToByte
               << "M, kernel output used size:"
               << total_used_size_list[static_cast<int>(AllocatorType::kKernelOutput)] / kMBToByte
               << "M, other used size:" << total_used_size_list[static_cast<int>(AllocatorType::kOther)] / kMBToByte
               << "M.";
}

void DynamicMemPoolBestFit::DumpDynamicMemPoolDebugInfo() {
  auto fn = [](const MemStatusManagerPtr &mem_mng, const std::string &mem_type) {
    MS_EXCEPTION_IF_NULL(mem_mng);
    size_t total_mem = 0;
    size_t total_used_mem = 0;
    size_t total_idle_mem1 = 0;
    size_t total_idle_mem2 = 0;
    // Dump the memory block info and memory buf info.
    MS_LOG(WARNING) << mem_type << " all mem_block info: counts[" << mem_mng->mem_block_list_.size() << "].";
    for (auto iter = mem_mng->mem_block_list_.begin(); iter != mem_mng->mem_block_list_.end(); ++iter) {
      total_mem += (*iter)->size();
      auto mem_buf_map = (*iter)->block_all_mem_buf_map_;
      MS_LOG(WARNING) << " MemBlock info: number[" << iter - mem_mng->mem_block_list_.begin() << "] mem_buf_counts["
                      << mem_buf_map.size() << "] base_address[" << (*iter)->device_addr() << "] block_size["
                      << (*iter)->size() << "].";
      for (auto iter_mem_buf = mem_buf_map.begin(); iter_mem_buf != mem_buf_map.end(); ++iter_mem_buf) {
        auto mem_buf = iter_mem_buf->second;
        MS_EXCEPTION_IF_NULL(mem_buf);
        if (mem_buf->status_ == DynamicMemBufStatus::kMemBufIdle) {
          total_idle_mem1 += mem_buf->size_;
        } else {
          total_used_mem += mem_buf->size_;
        }
        MS_LOG(INFO) << "  MemBuf info: address[" << mem_buf->device_addr_ << "] size[" << mem_buf->size_ << "] status["
                     << kBufStatusString.at(mem_buf->status_) << "] name[" << mem_buf->allocator_name_ << "] type["
                     << kAllocatorTypeString.at(mem_buf->allocator_type_) << "].";
      }
    }
    // Dump all the idle memory buf info.
    MS_LOG(WARNING) << mem_type << " all idle mem_buf info: counts[" << mem_mng->idle_mem_buf_map_.size() << "].";
    for (auto iter_idle = mem_mng->idle_mem_buf_map_.begin(); iter_idle != mem_mng->idle_mem_buf_map_.end();
         ++iter_idle) {
      auto mem_buf = iter_idle->second;
      MS_EXCEPTION_IF_NULL(mem_buf);
      total_idle_mem2 += mem_buf->size_;
      MS_LOG(INFO) << " Idle mem_buf info: size[" << mem_buf->size_ << "] address[" << mem_buf->device_addr_
                   << "] status[" << kBufStatusString.at(mem_buf->status_) << "].";
    }
    // Dump the memory statistical info.
    MS_LOG(WARNING) << mem_type << " total allocated memory[" << total_mem << "], used memory[" << total_used_mem
                    << "], idle memory[" << total_idle_mem1 << "].";
    if (total_idle_mem1 != total_idle_mem2) {
      MS_LOG(ERROR) << "Check error: the idle memory in the mem_block is not equal the global idle memory.";
    }
    if (total_mem != total_used_mem + total_idle_mem1) {
      MS_LOG(ERROR) << "Check error: the the total memory is not equal the sum of used memory and idle memory.";
    }
  };

  MS_LOG(WARNING) << "Start dump dynamic memory pool debug info.";
  fn(common_mem_, std::string(kCommonMem));
  fn(persistent_mem_, std::string(kPersistentParamMem));
  MS_LOG(WARNING) << "Finish dump dynamic memory pool debug info.";
}

// The statistics information.
size_t DynamicMemPoolBestFit::TotalMemStatistics() const {
  return common_mem_->mps_.total_mem_size_ + persistent_mem_->mps_.total_mem_size_;
}
size_t DynamicMemPoolBestFit::TotalUsedMemStatistics() const {
  return common_mem_->mps_.total_used_mem_size_ + persistent_mem_->mps_.total_used_mem_size_;
}
size_t DynamicMemPoolBestFit::UsedMemPeakStatistics() const {
  return common_mem_->mps_.used_mem_peak_size_ + persistent_mem_->mps_.used_mem_peak_size_;
}
}  // namespace device
}  // namespace mindspore
