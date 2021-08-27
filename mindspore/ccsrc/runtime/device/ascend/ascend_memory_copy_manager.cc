/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/ascend_memory_copy_manager.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/rt.h"
#include "runtime/event.h"
#include "graphengine/inc/external/acl/error_codes/rt_error_codes.h"

namespace mindspore {
namespace device {
namespace ascend {
void AscendMemCopyManager::Init() {
  auto ret = rtStreamCreateWithFlags(&swap_in_stream_, 0, RT_STREAM_HUGE);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtStreamCreate, ret[" << ret << "]";
  }
  ret = rtStreamCreateWithFlags(&swap_out_stream_, 0, RT_STREAM_HUGE);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtStreamCreate, ret[" << ret << "]";
  }
}


void AscendMemCopyManager::AddMemSwapOutTask(const DeviceAddressPtr &device_address, const HostAddress &host_addr) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(host_addr.addr);
  rtEvent_t event = nullptr;
  auto ret = rtEventCreate(&event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtEventCreate, ret[" << ret << "]";
  }
  const auto device_ptr = device_address->GetPtr();
  MS_EXCEPTION_IF_NULL(device_ptr);
  device_address->set_status(DeviceAddressStatus::kInDeviceToHost);

  const size_t real_device_size = std::min(device_address->GetSize(), host_addr.size);
  ret = rtMemcpyAsync(host_addr.addr, host_addr.size, device_ptr, real_device_size, RT_MEMCPY_DEVICE_TO_HOST, swap_out_stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtMemcpyAsync, ret[" << ret << "]";
  }

  ret = rtEventRecord(event, swap_out_stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtEventRecord, ret[" << ret << "]";
  }
  swap_out_queue_.emplace(device_address, event);
}

void AscendMemCopyManager::AddMemSwapInTask(const DeviceAddressPtr &device_address, const HostAddress &host_addr,
                                         bool profiling, float *cost_time) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(host_addr.addr);
  rtEvent_t start = nullptr;
  rtEvent_t end = nullptr;
  if (profiling) {
    auto ret = rtEventCreate(&start);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventCreate, ret[" << ret << "]";
    }
    ret = rtEventCreate(&end);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventCreate, ret[" << ret << "]";
    }
    ret = rtEventRecord(start, swap_in_stream_);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventRecord, ret[" << ret << "]";
    }
  } else {
    auto ret = rtEventCreate(&end);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventCreate, ret[" << ret << "]";
    }
  }
  const auto device_ptr = device_address->GetMutablePtr();
  MS_EXCEPTION_IF_NULL(device_ptr);
  device_address->set_status(DeviceAddressStatus::kInHostToDevice);

  auto ret = rtMemcpyAsync(device_ptr, device_address->GetSize(), host_addr.addr, host_addr.size, RT_MEMCPY_HOST_TO_DEVICE, swap_in_stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtMemcpyAsync, ret[" << ret << "]";
  }
  ret = rtEventRecord(end, swap_in_stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtEventRecord, ret[" << ret << "]";
  }
  if (profiling) {
    ret = rtEventSynchronize(start);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventSynchronize, ret[" << ret << "]";
    }
    ret = rtEventSynchronize(end);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventSynchronize, ret[" << ret << "]";
    }
    ret = rtEventElapsedTime(cost_time, start, end);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventElapsedTime, ret[" << ret << "]";
    }
    ret = rtEventDestroy(start);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventDestroy, ret[" << ret << "]";
    }
  }
  swap_in_queue_.emplace(device_address, end);
}

void AscendMemCopyManager::AddMemSwapOutTaskMock(const DeviceAddressPtr &device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  device_address->set_status(DeviceAddressStatus::kInDeviceToHost);
  swap_out_queue_mock_.emplace(device_address);
}

void AscendMemCopyManager::AddMemSwapInTaskMock(const DeviceAddressPtr &device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  device_address->set_status(DeviceAddressStatus::kInHostToDevice);
  swap_in_queue_mock_.emplace(device_address);
}

bool AscendMemCopyManager::SyncMemCopyStream(SwapKind swap_kind) {
  if (swap_kind == SwapKind::kDeviceToHost) {
    return (rtStreamSynchronize(swap_out_stream_) == RT_ERROR_NONE);
  } else {
    return (rtStreamSynchronize(swap_in_stream_) == RT_ERROR_NONE);
  }
}

DeviceAddressPtr AscendMemCopyManager::UpdateSwapOutQueue() {
  if (swap_out_queue_.empty()) {
    return nullptr;
  }
  auto &task = swap_out_queue_.front();
  auto device_address = task.first;
  auto &event = task.second;
  auto ret = rtEventQuery(event);
  if (ret != RT_ERROR_NONE) {
    return nullptr;
  }
  ret = rtEventDestroy(event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtEventDestroy, ret[" << ret << "]";
  }
  swap_out_queue_.pop();
  return device_address;
}

DeviceAddressPtr AscendMemCopyManager::UpdateSwapInQueue() {
  if (swap_in_queue_.empty()) {
    return nullptr;
  }
  auto &task = swap_in_queue_.front();
  auto device_address = task.first;
  auto &event = task.second;
  auto ret = rtEventQuery(event);
  if (ret != RT_ERROR_NONE) {
    return nullptr;
  }
  ret = rtEventDestroy(event);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtEventDestroy, ret[" << ret << "]";
  }
  swap_in_queue_.pop();
  return device_address;
}

DeviceAddressPtr AscendMemCopyManager::UpdateSwapOutQueueMock() {
  if (swap_out_queue_mock_.empty()) {
    return nullptr;
  }
  auto device_address = swap_out_queue_mock_.front();
  swap_out_queue_mock_.pop();
  return device_address;
}

DeviceAddressPtr AscendMemCopyManager::UpdateSwapInQueueMock() {
  if (swap_in_queue_mock_.empty()) {
    return nullptr;
  }
  auto device_address = swap_in_queue_mock_.front();
  swap_in_queue_mock_.pop();
  return device_address;
}

bool AscendMemCopyManager::AllocHostPinnedMem(size_t size, void **addr) const {
  auto ret = rtMallocHost(addr, size);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtMallocHost, ret[" << ret << "]";
  }
  return true;
}

void AscendMemCopyManager::FreeHostPinnedMem(void *addr) const {
  auto ret = rtFreeHost(addr);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call rtFreecHost, ret[" << ret << "]";
  }
}

void AscendMemCopyManager::ClearSwapQueue() {
  if (!SyncMemCopyStream(SwapKind::kDeviceToHost)) {
    MS_LOG(EXCEPTION) << "SyncMemCopyStream(DeviceToHost) failed";
  }
  if (!SyncMemCopyStream(SwapKind::kHostToDevice)) {
    MS_LOG(EXCEPTION) << "SyncMemCopyStream(DeviceToHost) failed";
  }

  while (!swap_out_queue_.empty()) {
    auto &event = swap_out_queue_.front().second;
    auto ret = rtEventDestroy(event);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventDestroy, ret[" << ret << "]";
    }
    swap_out_queue_.pop();
  }
  while (!swap_in_queue_.empty()) {
    auto &event = swap_in_queue_.front().second;
    auto ret = rtEventDestroy(event);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Call rtEventDestroy, ret[" << ret << "]";
    }
    swap_in_queue_.pop();
  }
}

void AscendMemCopyManager::ClearSwapQueueMock() {
  while (!swap_out_queue_mock_.empty()) {
    swap_out_queue_mock_.pop();
  }
  while (!swap_in_queue_mock_.empty()) {
    swap_in_queue_mock_.pop();
  }
}
}  // namespace ascend
} // namespace device
} // namespace mindspore
