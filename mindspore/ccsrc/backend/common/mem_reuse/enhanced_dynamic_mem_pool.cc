/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "include/backend/mem_reuse/enhanced_dynamic_mem_pool.h"

#include "utils/log_adapter.h"
#ifdef ENABLE_DEBUGGER
#include "plugin/device/cpu/hal/profiler/cpu_profiling.h"
#endif

namespace mindspore {
namespace device {
DeviceMemPtr EnhancedDynamicMemPool::AllocTensorMem(size_t size, bool from_persistent_mem, bool need_recycle,
                                                    uint32_t stream_id) {
  MS_LOG(DEBUG) << "Allocate tensor mem, size : " << size << ", from_persistent_mem : " << from_persistent_mem
                << ", need_recycle : " << need_recycle << ", stream_id : " << stream_id << ".";
  LockGuard lock(lock_);
  const auto [mem_buf, allocator] = AbstractDynamicMemPool::AllocMemBuf(size, from_persistent_mem, stream_id);
  if (mem_buf == nullptr) {
    MS_LOG(DEBUG) << "Allocate tensor mem, return nullptr.";
    return nullptr;
  }

  mem_buf->SetDebugInfo();
  addr_mem_buf_allocators_.emplace(mem_buf->addr_, std::make_pair(mem_buf, allocator));
  auto device_addr = mem_buf->addr_;

#ifdef ENABLE_DEBUGGER
  // Cpu profiler record.
  static auto profiler_inst = profiler::cpu::CPUProfiler::GetInstance();
  MS_EXCEPTION_IF_NULL(profiler_inst);
  if (profiler_inst->GetEnableFlag() && profiler_inst->GetProfileMemoryFlag()) {
    profiler_inst->RecordMemoryPoolInfo(TotalUsedMemStatistics(), TotalMemStatistics(),
                                        TotalUsedByEventMemStatistics());
  }
#endif

  // Adapt for dry run.
  if (common::IsNeedProfileMemory()) {
    MS_LOG(WARNING) << "Need Profile Memory, Memory pool alloc, total mem: " << TotalMemStatistics()
                    << ", peak mem: " << UsedMemPeakStatistics() << ", in use mem: " << TotalUsedMemStatistics()
                    << ", used by event mem: " << TotalUsedByEventMemStatistics()
                    << ", device address addr: " << device_addr << ", size: " << size
                    << ", from persistent mem: " << from_persistent_mem << ", need recycle: " << need_recycle;
  }

  MS_LOG(DEBUG) << "Allocate tensor mem, return : " << device_addr << ", stat : " << mem_stat_.ToJson() << ".";
  return device_addr;
}

std::vector<DeviceMemPtr> EnhancedDynamicMemPool::AllocContinuousTensorMem(const std::vector<size_t> &size_list,
                                                                           uint32_t stream_id) {
  MS_LOG(DEBUG) << "Alloc continuous tensor mem.";
  return AbstractDynamicMemPool::AllocContinuousTensorMem(size_list, stream_id);
}

bool EnhancedDynamicMemPool::DoFreeTensorMem(const DeviceMemPtr &device_addr) {
  MS_LOG(DEBUG) << "Do free tensor mem : " << device_addr << ".";
  bool ret = AbstractDynamicMemPool ::DoFreeTensorMem(device_addr);
  if (ret) {
#ifdef ENABLE_DEBUGGER
    // Cpu profiler record.
    static auto profiler_inst = profiler::cpu::CPUProfiler::GetInstance();
    MS_EXCEPTION_IF_NULL(profiler_inst);
    if (profiler_inst->GetEnableFlag() && profiler_inst->GetProfileMemoryFlag()) {
      profiler_inst->RecordMemoryPoolInfo(TotalUsedMemStatistics(), TotalMemStatistics(),
                                          TotalUsedByEventMemStatistics());
    }
#endif

    // Adapt for dry run.
    if (common::IsNeedProfileMemory()) {
      MS_LOG(WARNING) << "Need Profile Memory, Memory pool free, total mem: " << TotalMemStatistics()
                      << ", peak mem: " << UsedMemPeakStatistics() << ", in use mem: " << TotalUsedMemStatistics()
                      << ", used by event mem: " << TotalUsedByEventMemStatistics()
                      << ", device address addr: " << device_addr << ".";
    }
  }
  return ret;
}

void EnhancedDynamicMemPool::FreePartTensorMems(const std::vector<DeviceMemPtr> &free_addrs,
                                                const std::vector<DeviceMemPtr> &keep_addrs,
                                                const std::vector<size_t> &keep_addr_sizes) {
  MS_LOG(DEBUG) << "Free part tensor mems.";
  AbstractDynamicMemPool::FreePartTensorMems(free_addrs, keep_addrs, keep_addr_sizes);
}
}  // namespace device
}  // namespace mindspore
