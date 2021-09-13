/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include <string>
#include "runtime/device/ascend/ascend_memory_manager.h"
#include "runtime/device/ascend/ascend_memory_pool.h"
#include "runtime/device/ascend/ascend_memory_adapter.h"
#include "utils/ms_context.h"
#include "runtime/mem.h"
#include "runtime/stream.h"
#ifndef ENABLE_SECURITY
#include "runtime/device/ascend/profiling/profiling_manager.h"
#include "profiler/device/ascend/memory_profiling.h"

using mindspore::device::ascend::ProfilingManager;
using mindspore::profiler::ascend::MemoryProfiling;
#endif

namespace mindspore {
namespace device {
namespace ascend {

void AscendMemoryManager::MallocDeviceMemory() {
  rtError_t rt_ret = rtStreamCreateWithFlags(&swap_in_stream_, 0, RT_STREAM_HUGE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtStreamCreateWithFlags failed, ret: " << rt_ret;
  }
  rt_ret = rtStreamCreateWithFlags(&swap_out_stream_, 0, RT_STREAM_HUGE);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtStreamCreateWithFlags failed, ret: " << rt_ret;
  }
  (void)AscendMemAdapter::GetInstance().Initialize();
}

void AscendMemoryManager::FreeDeviceMemory() {
  rtError_t rt_ret = rtStreamDestroy(&swap_in_stream_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtStreamDestroy failed, ret: " << rt_ret;
  }
  rt_ret = rtStreamDestroy(&swap_out_stream_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rt api rtStreamDestroy failed, ret: " << rt_ret;
  }
  (void)AscendMemAdapter::GetInstance().DeInitialize();
}

void AscendMemoryManager::ResetDynamicMemory() { (void)AscendMemAdapter::GetInstance().ResetDynamicMemory(); }

void AscendMemoryManager::ClearGlobalIdleMem() { AscendMemoryPool::GetInstance().ResetIdleMemBuf(); }

uint64_t AscendMemoryManager::GetMsMaxMemSize() { return AscendMemAdapter::GetInstance().MaxHbmSizeForMs(); }

void *AscendMemoryManager::MallocDevice(size_t size) {
  auto align_size = GetCommonAlignSize(size);
  return AscendMemoryPool::GetInstance().AllocTensorMem(align_size);
}

void *AscendMemoryManager::MallocMemFromMemPool(size_t size) {
  auto align_size = GetCommonAlignSize(size);
  auto device_ptr = AscendMemoryPool::GetInstance().AllocTensorMem(align_size);
  while (device_ptr == nullptr && !swap_out_event_queue_.empty()) {
    SyncAndFreeOneSwapOutTask();
    device_ptr = AscendMemoryPool::GetInstance().AllocTensorMem(align_size);
  }
  MS_EXCEPTION_IF_NULL(device_ptr);
  return device_ptr;
}

void AscendMemoryManager::FreeMemFromMemPool(void *device_ptr) {
  AscendMemoryPool::GetInstance().FreeTensorMem(device_ptr);
}

uint8_t *AscendMemoryManager::MallocStaticMem(size_t size, bool communication_mem, uint32_t graph_id) {
  size_t align_size = 0;
  if (communication_mem) {
    align_size = GetCommunicationAlignSize(size);
  } else {
    align_size = GetCommonAlignSize(size);
  }
  MS_LOG(INFO) << "Malloc Memory for Static: size[" << align_size << "] communication_mem:" << communication_mem;

#ifndef ENABLE_SECURITY
  if (MemoryProfiling::GetInstance().IsMemoryProfilingEnable() && graph_id != kInvalidGraphId) {
    auto node = MemoryProfiling::GetInstance().GetGraphMemoryNode(graph_id);
    if (node == nullptr) {
      node = MemoryProfiling::GetInstance().AddGraphMemoryNode(graph_id);
      MS_LOG(INFO) << "Add graph memory node for static memory profiling, graph id is " << graph_id;
    }

    node->AddStaticMemorySize(SizeToUint(align_size));
  }
#endif

  uint8_t *alloc_address = reinterpret_cast<uint8_t *>(AscendMemoryPool::GetInstance().AllocTensorMem(align_size));
  MS_EXCEPTION_IF_NULL(alloc_address);
  // create protect area [kMemAlignSize -- data -- kMemAlignSize] for communication node memory
  return communication_mem ? alloc_address + kMemAlignSize : alloc_address;
}

uint8_t *AscendMemoryManager::MallocDynamicMem(size_t size, bool communication_mem) {
  size_t align_size = 0;
  if (communication_mem) {
    align_size = GetCommunicationAlignSize(size);
  } else {
    align_size = GetCommonAlignSize(size);
  }
  MS_LOG(INFO) << "Malloc Memory for Dynamic: size[" << align_size << "] communication_mem: " << communication_mem;

  uint8_t *alloc_address = reinterpret_cast<uint8_t *>(AscendMemAdapter::GetInstance().MallocDynamicDevMem(align_size));
  MS_EXCEPTION_IF_NULL(alloc_address);
  // create protect area [kMemAlignSize -- data -- kMemAlignSize] for communication node memory
  return communication_mem ? alloc_address + kMemAlignSize : alloc_address;
}

void AscendMemoryManager::MallocSomasDynamicMem(const session::KernelGraph &graph) {
  MemoryManager::MallocSomasDynamicMem(graph);
#ifndef ENABLE_SECURITY
  if (MemoryProfiling::GetInstance().IsMemoryProfilingEnable()) {
    MS_EXCEPTION_IF_NULL(somas_reuse_util_ptr_);
    somas_reuse_util_ptr_->ConvertToProfilingNode(graph.graph_id());
  }
#endif
}

// communication memory: [512align_size + data + 512align_size]
// return the pointer to the start of data address.
uint8_t *AscendMemoryManager::MallocCommunicationMemFromMemPool(size_t size) {
  auto align_size = GetCommunicationAlignSize(size);
  uint8_t *base_ptr = reinterpret_cast<uint8_t *>(AscendMemoryPool::GetInstance().AllocTensorMem(align_size));
  MS_EXCEPTION_IF_NULL(base_ptr);
  return base_ptr + kMemAlignSize;
}

size_t AscendMemoryManager::GetAvailableMemSize() {
  auto available_mem_size = AscendMemoryPool::GetInstance().free_mem_size() +
                            AscendMemoryPool::GetInstance().total_mem_statistics() -
                            AscendMemoryPool::GetInstance().used_mem_statistics();
  return available_mem_size;
}

void AscendMemoryManager::SwapInAsync(void *device_ptr, void *host_ptr, size_t mem_size, void *prefix_stream,
                                      void *suffix_stream) {
  if (prefix_stream != nullptr) {
    auto prefix_event = std::make_shared<AscendEvent>();
    prefix_event->set_record_stream(prefix_stream);
    prefix_event->set_wait_stream(swap_in_stream_);
    prefix_event->RecordEvent();
    prefix_event->WaitEvent();
  }
  auto ret_rt_memcpy =
    rtMemcpyAsync(device_ptr, mem_size, host_ptr, mem_size, RT_MEMCPY_HOST_TO_DEVICE, swap_in_stream_);

  if (ret_rt_memcpy != RT_ERROR_NONE) {
    MS_EXCEPTION(DeviceProcessError) << "SwapIn rtMemcpyAsync failed.";
  }
  auto suffix_event = std::make_shared<AscendEvent>();
  suffix_event->set_record_stream(swap_in_stream_);
  suffix_event->RecordEvent();
  if (suffix_stream != nullptr) {
    suffix_event->set_wait_stream(suffix_stream);
    suffix_event->WaitEvent();
  }
  swap_in_event_queue_.emplace(suffix_event, host_ptr);
}

void AscendMemoryManager::SwapOutAsync(void *host_ptr, void *device_ptr, size_t mem_size, void *prefix_stream,
                                       void *suffix_stream) {
  if (prefix_stream != nullptr) {
    auto prefix_event = std::make_shared<AscendEvent>();
    prefix_event->set_record_stream(prefix_stream);
    prefix_event->set_wait_stream(swap_out_stream_);
    prefix_event->RecordEvent();
    prefix_event->WaitEvent();
  }
  auto ret_rt_memcpy =
    rtMemcpyAsync(host_ptr, mem_size, device_ptr, mem_size, RT_MEMCPY_DEVICE_TO_HOST, swap_out_stream_);
  if (ret_rt_memcpy != RT_ERROR_NONE) {
    MS_EXCEPTION(DeviceProcessError) << "SwapOut rtMemcpyAsync failed.";
  }
  auto suffix_event = std::make_shared<AscendEvent>();
  suffix_event->set_record_stream(swap_out_stream_);
  suffix_event->RecordEvent();
  if (suffix_stream != nullptr) {
    suffix_event->set_wait_stream(suffix_stream);
    suffix_event->WaitEvent();
  }
  swap_out_event_queue_.emplace(suffix_event, device_ptr);
}

void *AscendMemoryManager::UpdateSwapTask(SwapEventQueue &swap_event_queue) {
  if (swap_event_queue.empty()) {
    return nullptr;
  }
  auto swap_task = swap_event_queue.front();
  if (!swap_task.first->QueryEventComplete()) {
    return nullptr;
  }
  swap_event_queue.pop();
  return swap_task.second;
}

void AscendMemoryManager::SyncAndFreeOneSwapOutTask() {
  if (swap_out_event_queue_.empty()) {
    return;
  }
  const auto swap_out_task = swap_out_event_queue_.front();
  if (!swap_out_task.first->QueryEventComplete()) {
    swap_out_task.first->SyncEvent();
  }
  FreeDevice(swap_out_task.second);
  swap_out_event_queue_.pop();
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
