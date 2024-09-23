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

#include "plugin/device/ascend/hal/device/ascend_memory_pool.h"

#include "plugin/device/ascend/hal/device/ascend_vmm_adapter.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
namespace ascend {

DefaultAscendMemoryPool::DefaultAscendMemoryPool() {
  MS_LOG(INFO) << "DefaultAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

DefaultEnhancedAscendMemoryPool::DefaultEnhancedAscendMemoryPool() {
  MS_LOG(INFO) << "DefaultEnhancedAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

DefaultEnhancedAscendMemoryPool::DefaultEnhancedAscendMemoryPool(
  const DefaultAscendMemoryPool *default_ascend_memory_pool) {
  stream_id_allocators_ = std::move(default_ascend_memory_pool->stream_id_allocators_);
  addr_mem_buf_allocators_ = std::move(default_ascend_memory_pool->addr_mem_buf_allocators_);
  stream_pair_mem_bufs_ = std::move(default_ascend_memory_pool->stream_pair_mem_bufs_);

  // todo : init mem stat
  mem_stat_.used_size_ = default_ascend_memory_pool->mem_stat_.used_size_;
  mem_stat_.peak_size_ = default_ascend_memory_pool->mem_stat_.peak_size_;
  mem_stat_.alloc_size_ = default_ascend_memory_pool->mem_stat_.alloc_size_;
  mem_stat_.used_by_event_size_ = default_ascend_memory_pool->mem_stat_.used_by_event_size_;
  mem_stat_.eager_free_size_ = default_ascend_memory_pool->mem_stat_.eager_free_size_;
  mem_stat_.temp_used_size_ = default_ascend_memory_pool->mem_stat_.temp_used_size_;
  mem_stat_.temp_used_by_event_size_ = default_ascend_memory_pool->mem_stat_.temp_used_by_event_size_;
  mem_stat_.temp_peak_size_ = default_ascend_memory_pool->mem_stat_.temp_peak_size_;
  mem_stat_.temp_alloc_size_ = default_ascend_memory_pool->mem_stat_.temp_alloc_size_;

  enable_vmm_ = default_ascend_memory_pool->enable_vmm_;
  common_unit_size_ = default_ascend_memory_pool->common_unit_size_;
  persist_unit_size_ = default_ascend_memory_pool->persist_unit_size_;
  eager_free_count_ = default_ascend_memory_pool->eager_free_count_;
  last_eager_free_count_ = default_ascend_memory_pool->last_eager_free_count_;
}

BestFitAscendMemoryPool::BestFitAscendMemoryPool() {
  MS_LOG(INFO) << "BestFitAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

std::shared_ptr<AbstractAscendMemoryPoolSupport> AscendMemoryPool::instance_ = nullptr;

bool AscendMemoryPool::EnableEnhancedMemoryPool() {
  std::shared_ptr<AbstractAscendMemoryPoolSupport> instance = instance_;
  if (instance_ != nullptr) {
    DefaultAscendMemoryPool *old_memory_pool = static_cast<DefaultAscendMemoryPool *>(instance.get());
    std::shared_ptr<AbstractAscendMemoryPoolSupport> pool =
      std::make_shared<DefaultEnhancedAscendMemoryPool>(old_memory_pool);
    instance_.swap(pool);
    return true;
  }
  return false;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
