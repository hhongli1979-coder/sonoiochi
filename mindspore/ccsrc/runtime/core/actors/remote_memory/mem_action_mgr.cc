/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "runtime/core/actors/remote_memory/mem_action_mgr.h"

#include "runtime/core/actors/remote_memory/mem_use_analyzer.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/runtime/hardware_abstract/stream/multi_stream_controller.h"
#include "runtime/core/actors/base/memory_manager_actor.h"

namespace mindspore {
namespace runtime {

KernelTensorPtrPairList MemActionMgr::CreatRemoteEvents(const RemoteActionPtrList &remote_actions,
                                                        const device::DeviceContext *device_context) {
  KernelTensorPtrPairList copy_create_kernel_tensors;
  for (const auto &remote_action : remote_actions) {
    const auto &event_type = remote_action->event_type;
    const auto &kernel_tensor = remote_action->kernel_tensor;
    MS_LOG(ERROR) << "Insert event: " << event_type;
    if (event_type == RemoteMemEventType::kDeviceToHost || event_type == RemoteMemEventType::kHostToDevice) {
      MS_EXCEPTION_IF_NULL(kernel_tensor);
      auto new_kernel_tensor =
        InsertCopyDataTask(remote_action->src_stream_id, device_context, event_type, kernel_tensor);
      copy_create_kernel_tensors.emplace_back(kernel_tensor, new_kernel_tensor);
    } else if (event_type == RemoteMemEventType::kRecordWithMemoryEvent) {
      InsertRecordWithMemoryEvent(remote_action->src_stream_id, device_context, kernel_tensor);
    } else if (event_type == RemoteMemEventType::kWaitWithMemoryEvent) {
      InsertWaitWithMemoryEvent(remote_action->dst_stream_id, device_context, kernel_tensor);
    } else if (event_type == RemoteMemEventType::kRecordWaitPairEvent) {
      InsertRecordWaitEvents(remote_action->src_stream_id, remote_action->dst_stream_id, device_context);
    } else {
      MS_LOG(EXCEPTION) << "Unsupport event type: " << event_type;
    }
  }
  return copy_create_kernel_tensors;
}

// Create CopyData task for kernel_tensor
kernel::KernelTensorPtr MemActionMgr::InsertCopyDataTask(uint32_t stream_id,
                                                         const device::DeviceContext *device_context,
                                                         RemoteMemEventType event_type,
                                                         const kernel::KernelTensorPtr &kernel_tensor) {
  constexpr size_t base_ref_count = 1;
  if (kernel_tensor->new_ref_count() > base_ref_count) {
    MS_LOG(ERROR) << "Can not move kernel tensor: " << kernel_tensor->ToString();
    return nullptr;
  }
  device::DeviceType src_ty;
  device::DeviceType dst_ty;
  if (event_type == RemoteMemEventType::kDeviceToHost) {
    src_ty = device::DeviceType::kAscend;
    dst_ty = device::DeviceType::kCPU;
  } else if (event_type == RemoteMemEventType::kHostToDevice) {
    src_ty = device::DeviceType::kCPU;
    dst_ty = device::DeviceType::kAscend;
  } else {
    MS_LOG(EXCEPTION) << "Unsupported event type " << event_type;
  }

  auto &src_addr = kernel_tensor->device_address();
  if (src_addr->GetDeviceType() != src_ty) {
    MS_LOG(EXCEPTION) << "Device type error: " << src_addr->GetDeviceType();
  }

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey src_key = {src_ty, device_id};
  auto src_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(src_key);
  MS_EXCEPTION_IF_NULL(src_ctx);

  if (event_type == RemoteMemEventType::kDeviceToHost &&
      !src_ctx->device_res_manager_->IsAbleFreeMemory(src_addr.get())) {
    MS_LOG(ERROR) << "Unable free: " << kernel_tensor << " , src_addr: " << src_addr;
    return nullptr;
  }

  device::DeviceContextKey dst_key = {dst_ty, device_id};
  device::DeviceContext *dst_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(dst_key);
  auto dst_addr = dst_ctx->device_res_manager_->CreateDeviceAddress();
  auto new_tensor =
    std::make_shared<kernel::KernelTensor>(dst_addr, kernel_tensor->GetShape(), kernel_tensor->GetType(), nullptr);
  new_tensor->set_size(kernel_tensor->GetSize());
  new_tensor->set_device_address(dst_addr);
  if (!dst_ctx->device_res_manager_->AllocateMemory(dst_addr.get(), stream_id)) {
    MS_LOG(EXCEPTION) << "Allocat memory for copy data task failed, dst device: " << dst_ty;
  }

  MS_LOG(ERROR) << "Kernel tensor: " << kernel_tensor->ToString() << " , dst: " << new_tensor->ToString();
  MS_LOG(ERROR) << "Device address: " << src_addr << " , dst: " << dst_addr;
  if (!AsyncCopy(dst_addr, src_addr, stream_id)) {
    MS_LOG(ERROR) << "Copy failed";
    dst_ctx->device_res_manager_->FreeMemory(dst_addr.get());
    return nullptr;
  }
  MS_LOG(ERROR) << "Launch success: " << new_tensor << " , to stream id: " << stream_id;

  return new_tensor;
}

// Check the corresponding event for kernel_tensor, if not found, return false
// Insert Wait event for kernel_tensor on stream_id, erase this kernel_tensor's event info
bool MemActionMgr::InsertWaitWithMemoryEvent(uint32_t stream_id, const device::DeviceContext *device_context,
                                   const kernel::KernelTensorPtr &kernel_tensor) {
  auto it = kernel_events_map.find(kernel_tensor);
  if (it == kernel_events_map.end()) {
    MS_LOG(ERROR) << "Invalid kernel tensor";
    return false;
  }
  auto &multi_stream_controller = device::DeviceContextManager::GetInstance().GetMultiStreamController(
    device_context->device_context_key().device_type_);
  multi_stream_controller->DispatchWaitEvent(stream_id, it->second);
  auto last_task_id_on_stream = multi_stream_controller->GetTaskIdOnStream(stream_id);
  MS_LOG(ERROR) << "Get current task id: " << last_task_id_on_stream << " , stream id: " << stream_id;
  kernel_events_map.erase(it);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey src_key = {kernel_tensor->GetDeviceType(), device_id};
  auto src_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(src_key);
  MS_EXCEPTION_IF_NULL(src_ctx);
  auto &src_addr = kernel_tensor->device_address();
  src_ctx->device_res_manager_->FreeMemory(src_addr.get());
  MS_LOG(ERROR) << "Finish insert wait";
  return true;
}

// Insert Record event for kernel_tensor on stream_id, using kernel_tensor as key, manage this event
bool MemActionMgr::InsertRecordWithMemoryEvent(uint32_t stream_id, const device::DeviceContext *device_context,
                                     const kernel::KernelTensorPtr &kernel_tensor) {
  auto &multi_stream_controller = device::DeviceContextManager::GetInstance().GetMultiStreamController(
    device_context->device_context_key().device_type_);
  auto event = multi_stream_controller->DispatchRecordEvent(stream_id);
  auto last_task_id_on_stream = multi_stream_controller->GetTaskIdOnStream(stream_id);
  MS_LOG(ERROR) << "Get current task id: " << last_task_id_on_stream << " , stream id: " << stream_id;
  kernel_events_map[kernel_tensor] = event;
  return true;
}

bool MemActionMgr::InsertRecordWaitEvents(uint32_t src_stream_id, uint32_t dst_stream_id,
                                          const device::DeviceContext *device_context) {
  // Insert record wait pair betweetn src_stream_id and dst_stream_id
  if (src_stream_id == dst_stream_id) {
    MS_LOG(EXCEPTION) << "No need insert events";
  }
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  auto &multi_stream_controller = device::DeviceContextManager::GetInstance().GetMultiStreamController(
    device_context->device_context_key().device_type_);
  MS_EXCEPTION_IF_NULL(multi_stream_controller);
  bool result = multi_stream_controller->DispatchRecordWaitEvent(src_stream_id, dst_stream_id);
  auto last_task_id_on_stream = multi_stream_controller->GetTaskIdOnStream(src_stream_id);
  MS_LOG(ERROR) << "Get current task id: " << last_task_id_on_stream << " , stream id: " << src_stream_id;
  auto last_task_id_on_stream2 = multi_stream_controller->GetTaskIdOnStream(dst_stream_id);
  MS_LOG(ERROR) << "Get current task id: " << last_task_id_on_stream2 << " , stream id: " << dst_stream_id;
  return result;
}

}  // namespace runtime
}  // namespace mindspore