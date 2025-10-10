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

#include "runtime/graph_scheduler/actor/remote_memory/mem_counted_cache.h"

#include "runtime/device/res_manager/hal_res_manager.h"
#include "utils/ms_context.h"
#include "utils/log_adapter.h"
#include "runtime/graph_scheduler/actor/remote_memory/mem_action_mgr.h"
#include "runtime/graph_scheduler/actor/remote_memory/mem_use_analyzer.h"

namespace mindspore {
namespace runtime {

void MemCountedCache::Init() {
  to_host_stream_ = MemUseAnalyzer::GetInstance().GetCopyToHostStreamId();
  to_device_stream_ = MemUseAnalyzer::GetInstance().GetCopyToDeviceStreamId();
}

size_t MemCountedCache::GetAvailableMemSize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  // Todo
  size_t used_mem = res_manager->GetTotalUsedMemStatistics();
  return used_mem;
}

std::vector<size_t> MemCountedCache::GetOverHorizonDeviceSize(size_t idx, size_t horizon) {
  std::vector<size_t> ret(horizon, 0);
  if (device_cache_.empty()) {
    return ret;
  }
  size_t cur_size = 0;
  size_t cur_horizon = horizon;
  for (auto it = device_cache_.rbegin(); it != device_cache_.rend(); ++it) {
    while (cur_horizon > 0 && it->next_use_idx < idx + cur_horizon) {
      ret[cur_horizon - 1] = cur_size;
      --cur_horizon;
    }
    if (cur_horizon == 0) {
      break;
    }
    cur_size += it->kernel_tensor->GetSize();
  }

  while (cur_horizon > 0) {
    ret[cur_horizon - 1] = cur_size;
    --cur_horizon;
  }

  return ret;
}

std::vector<size_t> MemCountedCache::GetInHorizonHostSize(size_t idx, size_t horizon) {
  std::vector<size_t> ret(horizon, 0);
  size_t cur_size = 0;
  size_t cur_horizon = 1;
  for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
    while (cur_horizon <= horizon && it->next_use_idx >= idx + cur_horizon) {
      ret[cur_horizon - 1] = cur_size;
      ++cur_horizon;
    }
    if (cur_horizon > horizon) {
      break;
    }
    cur_size += it->kernel_tensor->GetSize();
  }
  while (cur_horizon <= horizon) {
    ret[cur_horizon - 1] = cur_size;
    ++cur_horizon;
  }
  return ret;
}

void MemCountedCache::CheckInputsAvailable(size_t idx,
                                           const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors,
                                           const device::DeviceContext *device_context) {
  RemoteActionPtrList action_list;
  for (auto kernel_tensor_info : kernel_tensors) {
    KernelTensorPtr kernel_tensor = kernel_tensor_info.first;
    size_t next_use_idx = kernel_tensor_info.second;
    auto it = copying_to_device_cache_.find(kernel_tensor);
    if (it != copying_to_device_cache_.end()) {
      KernelTensorPtr old_kernel_tensor = it->second;
      auto it_host_cache =
        std::find_if(host_cache_.begin(), host_cache_.end(),
                     [&old_kernel_tensor](const TensorInfo &r) { return r.kernel_tensor == old_kernel_tensor; });
      if (it_host_cache != host_cache_.end()) {
        TensorInfo new_tensor_info(kernel_tensor, next_use_idx, false);
        if (idx == next_use_idx) {
          new_tensor_info.need_free = true;
        }
        host_cache_.erase(it_host_cache);
        device_cache_.insert(new_tensor_info);
      }
      auto action = std::make_shared<RemoteAction>(RemoteMemEventType::kWaitEvent, kernel_tensor, to_device_stream_,
                                                   kernel_tensor->stream_id());
      action_list.emplace_back(action);
    } else {
      auto it_device_cache =
        std::find_if(device_cache_.begin(), device_cache_.end(),
                     [&kernel_tensor](const TensorInfo &r) { return r.kernel_tensor == kernel_tensor; });
      if (it_device_cache != device_cache_.end()) {
        TensorInfo new_tensor_info(kernel_tensor, next_use_idx, false);
        if (idx == next_use_idx) {
          new_tensor_info.need_free = true;
        }
        device_cache_.erase(it_device_cache);
        device_cache_.insert(new_tensor_info);
      }
    }
  }
  (void)MemActionMgr::GetInstance().CreatRemoteEvents(action_list, device_context);
}

void MemCountedCache::CleanExpiredDeviceTensors(size_t current_idx) {
  for (auto it = device_cache_.begin(); it != device_cache_.end();) {
    if (it->next_use_idx > current_idx) {
      break;
    }

    if (it->next_use_idx == current_idx && it->need_free) {
      it = device_cache_.erase(it);
    } else {
      ++it;
    }
  }
}

void MemCountedCache::InsertNewTensorsToDevice(
  const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors_info) {
  for (auto &kernel_tensor_info : kernel_tensors_info) {
    TensorInfo item(kernel_tensor_info.first, kernel_tensor_info.second, false);
    device_cache_.insert(item);
  }
}

KernelTensorPtrPairList MemCountedCache::LoadAllWithinHorizon(size_t current_idx, size_t horizon, uint32_t stream_id,
                                                              const device::DeviceContext *device_context) {
  RemoteActionPtrList host_to_device_actions;
  auto record_wait_action =
    std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, stream_id, to_device_stream_);
  host_to_device_actions.emplace_back(record_wait_action);
  for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
    if (it->next_use_idx >= current_idx + horizon) {
      break;
    }

    auto action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kHostToDevice, it->kernel_tensor, to_device_stream_);
    host_to_device_actions.emplace_back(action);
    auto record_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordEvent, it->kernel_tensor, to_device_stream_);
    host_to_device_actions.emplace_back(record_action);
  }
  if (host_to_device_actions.size() == 1) {
    host_to_device_actions.clear();
  }
  KernelTensorPtrPairList kernel_tensor_pair_list;
  if (!host_to_device_actions.empty()) {
    kernel_tensor_pair_list = MemActionMgr::GetInstance().CreatRemoteEvents(host_to_device_actions, device_context);
    for (const auto &kernel_tensor_pair : kernel_tensor_pair_list) {
      copying_to_device_cache_.emplace(kernel_tensor_pair.second, kernel_tensor_pair.first);
    }
  }
  return kernel_tensor_pair_list;
}

KernelTensorPtrPairList MemCountedCache::OffloadAndPrefetchTensors(size_t current_idx, size_t horizon,
                                                                   uint32_t stream_id, size_t need_load_size,
                                                                   size_t available_mem,
                                                                   const device::DeviceContext *device_context) {
  RemoteActionPtrList device_to_host_actions;
  RemoteActionPtrList host_to_device_actions;
  KernelTensorPtrPairList result;
  size_t need_offload_size = need_load_size - available_mem + buffer_size_;
  size_t has_offload_size = 0;
  for (auto it = device_cache_.rbegin(); it != device_cache_.rend(); ++it) {
    has_offload_size += it->kernel_tensor->GetSize();
    auto action = std::make_shared<RemoteAction>(RemoteMemEventType::kDeviceToHost, it->kernel_tensor, stream_id);
    device_to_host_actions.emplace_back(action);
    if (has_offload_size >= need_offload_size) {
      break;
    }
  }
  auto offload_pairs = MemActionMgr::GetInstance().CreatRemoteEvents(device_to_host_actions, device_context);
  for (auto &pair : offload_pairs) {
    copying_to_host_cache_.emplace(pair.second, pair.first);
    result.emplace_back(pair);
  }

  auto record_wait_action =
    std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, stream_id, to_device_stream_);
  host_to_device_actions.emplace_back(record_wait_action);
  for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
    if (it->next_use_idx >= current_idx + horizon) {
      break;
    }
    auto action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kHostToDevice, it->kernel_tensor, to_device_stream_);
    host_to_device_actions.emplace_back(action);
    auto record_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordEvent, it->kernel_tensor, to_device_stream_);
    host_to_device_actions.emplace_back(record_action);
  }

  if (host_to_device_actions.size() == 1) {
    host_to_device_actions.clear();
  }
  if (!host_to_device_actions.empty()) {
    KernelTensorPtrPairList kernel_tensor_pair_list =
      MemActionMgr::GetInstance().CreatRemoteEvents(host_to_device_actions, device_context);
    for (const auto &kernel_tensor_pair : kernel_tensor_pair_list) {
      copying_to_device_cache_.emplace(kernel_tensor_pair.second, kernel_tensor_pair.first);
      result.emplace_back(kernel_tensor_pair);
    }
  }

  return result;
}

KernelTensorPtrPairList MemCountedCache::ProcessOutput(
  const device::DeviceContext *device_context, uint32_t stream_id, size_t idx,
  const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors_info) {
  CleanExpiredDeviceTensors(idx);
  InsertNewTensorsToDevice(kernel_tensors_info);

  constexpr size_t horizon = 10;
  size_t available_mem = GetAvailableMemSize();
  std::vector<size_t> max_offload_sizes = GetOverHorizonDeviceSize(idx, horizon);
  std::vector<size_t> need_load_sizes = GetInHorizonHostSize(idx, horizon);

  size_t new_horizon = 0;
  for (size_t i = horizon; i > 0; --i) {
    size_t load_size = need_load_sizes[i - 1];
    size_t max_offload_size = max_offload_sizes[i - 1];

    if (load_size + buffer_size_ <= max_offload_size + available_mem) {
      new_horizon = i;
      break;
    }
  }

  if (new_horizon == 0) {
    // ToDo can't load
    KernelTensorPtrPairList ret;
    return ret;
  }

  size_t total_load_size = need_load_sizes[new_horizon];
  if (total_load_size + buffer_size_ < available_mem) {
    return LoadAllWithinHorizon(idx, new_horizon, stream_id, device_context);
  }

  return OffloadAndPrefetchTensors(idx, new_horizon, stream_id, total_load_size, available_mem, device_context);
}

void MemCountedCache::UpdateTensorStatus(const KernelTensorPtr &kernel_tensor, RemoteMemEventType event_type) {
  if (event_type == RemoteMemEventType::kDeviceToHost) {
    auto it = copying_to_host_cache_.find(kernel_tensor);
    if (it != copying_to_host_cache_.end()) {
      auto old_kernel_tensor = it->second;
      auto iter = std::find_if(device_cache_.begin(), device_cache_.end(), [&old_kernel_tensor](const TensorInfo &r) {
        return r.kernel_tensor == old_kernel_tensor;
      });
      if (iter != device_cache_.end()) {
        TensorInfo new_tensor_info(kernel_tensor, iter->next_use_idx, iter->need_free);
        host_cache_.insert(new_tensor_info);
        device_cache_.erase(iter);
      }
      copying_to_host_cache_.erase(kernel_tensor);
    }
  }

  if (event_type == RemoteMemEventType::kHostToDevice) {
    auto it = copying_to_device_cache_.find(kernel_tensor);
    if (it != copying_to_device_cache_.end()) {
      auto old_kernel_tensor = it->second;
      auto iter = std::find_if(host_cache_.begin(), host_cache_.end(), [&old_kernel_tensor](const TensorInfo &r) {
        return r.kernel_tensor == old_kernel_tensor;
      });
      if (iter != host_cache_.end()) {
        TensorInfo new_tensor_info(kernel_tensor, iter->next_use_idx, iter->need_free);
        device_cache_.insert(new_tensor_info);
        host_cache_.erase(iter);
      }
      copying_to_device_cache_.erase(kernel_tensor);
    }
  }
}

}  // namespace runtime
}  // namespace mindspore
