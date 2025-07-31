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

#include "plugin/device/gpu/hal/device/gpu_memory_copy_manager.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"
#include "plugin/res_manager/gpu/device/gpu_device_manager.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace device {
namespace gpu {
void GPUMemCopyManager::Init() {
  CHECK_OP_RET_WITH_EXCEPT(GPUDeviceManager::GetInstance().CreateStream(&swap_out_stream_),
                           "Failed to create CUDA stream of memory swap out.");
  CHECK_OP_RET_WITH_EXCEPT(GPUDeviceManager::GetInstance().CreateStream(&swap_in_stream_),
                           "Failed to create CUDA stream of memory swap in.");
}

void GPUMemCopyManager::AddMemSwapOutTask(const DeviceAddressPtr &device_address, const HostAddress &host_addr) {
  MS_LOG(EXCEPTION) << "Not supported.";
}

void GPUMemCopyManager::AddMemSwapInTask(const DeviceAddressPtr &device_address, const HostAddress &host_addr,
                                         bool profiling, float *cost_time) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(host_addr.addr);
  MS_LOG(EXCEPTION) << "Not supported.";
}

void GPUMemCopyManager::AddMemSwapOutTaskMock(const DeviceAddressPtr &device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_LOG(EXCEPTION) << "Not supported.";
}

void GPUMemCopyManager::AddMemSwapInTaskMock(const DeviceAddressPtr &device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_LOG(EXCEPTION) << "Not supported.";
}

bool GPUMemCopyManager::SyncMemCopyStream(SwapKind swap_kind) {
  if (swap_kind == SwapKind::kDeviceToHost) {
    return GPUDeviceManager::GetInstance().SyncStream(swap_out_stream_);
  } else {
    return GPUDeviceManager::GetInstance().SyncStream(swap_in_stream_);
  }
}

DeviceAddressPtr GPUMemCopyManager::UpdateSwapOutQueue() {
  if (swap_out_queue_.empty()) {
    return nullptr;
  }
  auto &task = swap_out_queue_.front();
  auto device_address = task.first;
  auto &event = task.second;
  bool finish_swap = CudaDriver::QueryEvent(event);
  if (!finish_swap) {
    return nullptr;
  }
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(event), "Failed to destroy CUDA event of swap out.");
  swap_out_queue_.pop();
  return device_address;
}

DeviceAddressPtr GPUMemCopyManager::UpdateSwapInQueue() {
  if (swap_in_queue_.empty()) {
    return nullptr;
  }
  auto &task = swap_in_queue_.front();
  auto device_address = task.first;
  auto &event = task.second;
  bool finish_swap = CudaDriver::QueryEvent(event);
  if (!finish_swap) {
    return nullptr;
  }
  CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(event), "Failed to destroy CUDA event of swap in.");
  swap_in_queue_.pop();
  return device_address;
}

DeviceAddressPtr GPUMemCopyManager::UpdateSwapOutQueueMock() {
  if (swap_out_queue_mock_.empty()) {
    return nullptr;
  }
  auto device_address = swap_out_queue_mock_.front();
  swap_out_queue_mock_.pop();
  return device_address;
}

DeviceAddressPtr GPUMemCopyManager::UpdateSwapInQueueMock() {
  if (swap_in_queue_mock_.empty()) {
    return nullptr;
  }
  auto device_address = swap_in_queue_mock_.front();
  swap_in_queue_mock_.pop();
  return device_address;
}

bool GPUMemCopyManager::AllocHostPinnedMem(size_t size, void **addr) const {
  auto alloc_size = CudaDriver::AllocHostPinnedMem(size, addr);
  return alloc_size == size;
}

void GPUMemCopyManager::FreeHostPinnedMem(void *addr) const { CudaDriver::FreeHostPinnedMem(addr); }

void GPUMemCopyManager::ClearSwapQueue() {
  CHECK_OP_RET_WITH_EXCEPT(SyncMemCopyStream(SwapKind::kDeviceToHost), "Failed to sync swap out stream");
  CHECK_OP_RET_WITH_EXCEPT(SyncMemCopyStream(SwapKind::kHostToDevice), "Failed to sync swap in stream");

  while (!swap_out_queue_.empty()) {
    auto &event = swap_out_queue_.front().second;
    CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(event), "Failed to destroy CUDA event of swap out.");
    swap_out_queue_.pop();
  }
  while (!swap_in_queue_.empty()) {
    auto &event = swap_in_queue_.front().second;
    CHECK_OP_RET_WITH_EXCEPT(CudaDriver::DestroyEvent(event), "Failed to destroy CUDA event of swap in.");
    swap_in_queue_.pop();
  }
}

void GPUMemCopyManager::ClearSwapQueueMock() {
  while (!swap_out_queue_mock_.empty()) {
    swap_out_queue_mock_.pop();
  }
  while (!swap_in_queue_mock_.empty()) {
    swap_in_queue_mock_.pop();
  }
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
