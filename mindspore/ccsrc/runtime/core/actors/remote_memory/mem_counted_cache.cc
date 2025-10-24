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

#include "runtime/core/actors/remote_memory/mem_counted_cache.h"

#include "utils/ms_context.h"
#include "utils/log_adapter.h"
#include "runtime/core/actors/remote_memory/mem_action_mgr.h"
#include "runtime/core/actors/remote_memory/mem_use_analyzer.h"
#include "runtime/hardware_abstract/device_context/device_context_manager.h"

namespace mindspore {
namespace runtime {

void PrintCache(std::set<TensorInfo> &cache) {
  for (const auto &cc : cache) {
    MS_LOG(ERROR) << cc.kernel_tensor << " " << cc.status << " " << cc.next_use_idx;
  }
}

void MemCountedCache::SetCopyStreamId(size_t copy_out_stream_id, size_t copy_in_stream_id) {
  to_host_stream_ = copy_out_stream_id;
  to_device_stream_ = copy_in_stream_id;
}

KernelTensorPtrPairList MemCountCache::Offload(size_t first_offloadable_idx, size_t need_size, size_t min_offload_size) {
  std::pair<size_t, size_t> mem_info = GetAvailableMemSize();
  KernelTensorPtrPairList ret;
  if (mem_info.first >= need_size) {
    return ret;
  }
  // if (available_mem.second >= need_size) {
  //   return ret;
  // }
  
  // constexpr size_t min_offload_size = 100 * kMBToByte;
  // std::pair<size_t, size_t> new_mem_info = GetAvailableMemSize();
  size_t has_free_size = 0;
  for (auto it = device_cache_.rbegin(); it != device_cache_.rend(); ++it) {
    if (it->next_use_idx <= first_offloadable_idx) {
      break;
    }
    if (it->status != TensorStatus::kReady) {
      continue;
    }
    size_t cur_tensor_size = it->kernel_tensor->GetSize();
    if (cur_tensor_size < min_offload_size) {
      continue;
    }
    auto record_wait_before_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, stream_id, to_host_stream_);
    auto action = std::make_shared<RemoteAction>(RemoteMemEventType::kDeviceToHost, it->kernel_tensor, to_host_stream_);
    auto record_wait_after_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, to_host_stream_, stream_id);
    RemoteActionPtrList action_list;
    action_list.emplace_back(record_wait_before_action);
    action_list.emplace_back(action);
    action_list.emplace_back(record_wait_after_action);
    auto offload_pairs = MemActionMgr::GetInstance().CreatRemoteEvents(action_list, device_context);
    for (auto &pair : offload_pairs) {
      ret.emplace_back(pair);
      UpdateTensorStatus(pair.first, RemoteMemEventType::kDeviceToHost);
      TensorInfo new_info(pair.second, it->next_use_idx, false, TensorStatus::kReady);
      host_cache_.insert(new_info);
    }

    auto new_mem_info = GetAvailableMemSize();
    if (new_mem_info.second - mem_info.second >= need_size) {
      break;
    }
  }

  // Todo judge if offload enough mem?

  return ret;
}

KernelTensorPtrPairList MemCountCache::Offload(size_t first_offloadable_idx, size_t need_size) {
  std::pair<size_t, size_t> available_card_size = GetDeviceAvailableMemSize();
  KernelTensorPtrPairList ret;
  if (available_card_size >= need_size) {
    return ret;
  }
  
  // constexpr size_t min_offload_size = 100 * kMBToByte;
  // std::pair<size_t, size_t> new_mem_info = GetAvailableMemSize();
  size_t has_free_size = 0;
  auto record_wait_before_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, stream_id, to_host_stream_);
  (void)MemActionMgr::GetInstance().CreatRemoteEvents(RemoteActionPtrList{record_wait_before_action}, device_context);
  size_t old_used_size = GetUsedMemSize();
  for (auto it = device_cache_.rbegin(); it != device_cache_.rend(); ++it) {
    if (it->next_use_idx <= first_offloadable_idx) {
      break;
    }
    if (it->status != TensorStatus::kReady) {
      continue;
    }
    size_t cur_tensor_size = it->kernel_tensor->GetSize();
    // if (cur_tensor_size < min_offload_size) {
    //   continue;
    // }
    
    auto action = std::make_shared<RemoteAction>(RemoteMemEventType::kDeviceToHost, it->kernel_tensor, to_host_stream_);
    auto offload_pairs = MemActionMgr::GetInstance().CreatRemoteEvents(RemoteActionPtrList{action}, device_context);
    // if (offload_pairs.empty()) {
    //   continue;
    // }
    size_t new_used_size = GetUsedMemSize();
    if (new_used_size >= old_used_size) {
      continue;
    }
    new_used_size = old_used_size;

    for (auto &pair : offload_pairs) {
      ret.emplace_back(pair);
      UpdateTensorStatus(pair.first, RemoteMemEventType::kDeviceToHost);
      TensorInfo new_info(pair.second, it->next_use_idx, false, TensorStatus::kReady);
      host_cache_.insert(new_info);
    }
    has_free_size += it->kernel_tensor->GetSize();
    if (has_free_size >= need_size) {
      break;
    }
  }
  auto record_wait_after_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, to_host_stream_, stream_id);
    (void)MemActionMgr::GetInstance().CreatRemoteEvents(RemoteActionPtrList{record_wait_after_action}, device_context);

  return ret;
}

std::pair<size_t, size_t> MemCountedCache::GetAvailableMemSize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);
  // Todo
  // size_t used_mem = device_context->device_res_manager_->GetTotalUsedMemStatistics();
  size_t total_used_mem = device_context->device_res_manager_->GetTotalMemStatistics();
  // size_t idle_mem = device_context->device_res_manager_->GetTotalIdleMemStatistics();
  if (total_used_mem > max_mem_) {
    MS_EXCEPTION(RuntimeError) << "Device memory not enough.";
  }
  MS_LOG(ERROR) << "***************used_mem***************: " << total_used_mem;
  MS_LOG(ERROR) << "***************available mem***************: " << max_mem_ - total_used_mem;
  std::pair<size_t, size_t> ret{max_mem_ - total_used_mem, max_mem_ - total_used_mem + idle_mem};
  return ret;
}

size_t MemCountedCache::GetIdleMemSize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);
  size_t idle_mem = device_context->device_res_manager_->GetTotalIdleMemStatistics();

  return idle_mem;
}

size_t MemCountedCache::GetDeviceAvailableMemSize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);
  size_t total_mem = device_context->device_res_manager_->GetTotalMemStatistics();
  if (max_mem_ < total_mem) {
    MS_EXCEPTION(RuntimeError) << "Device memory not enough.";
  }

  return max_mem_ - total_mem;
}

size_t MemCountedCache::GetUsedMemSize() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);
  size_t used_mem = device_context->device_res_manager_->GetTotalUsedMemStatistics();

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
    while (cur_horizon > 0 && it->next_use_idx <= idx + cur_horizon) {
      ret[cur_horizon - 1] = cur_size;
      --cur_horizon;
    }
    if (cur_horizon == 0) {
      break;
    }
    if (it->status != TensorStatus::kReady) {
      continue;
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
    while (cur_horizon <= horizon && it->next_use_idx > idx + cur_horizon) {
      ret[cur_horizon - 1] = cur_size;
      ++cur_horizon;
    }
    if (cur_horizon > horizon) {
      break;
    }
    // Todo
    if (it->status != TensorStatus::kReady) {
      continue;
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
  // RemoteActionPtrList action_list;
  MS_LOG(ERROR) << "***************CheckInputsAvailable begin***************" << idx;
  MS_LOG(ERROR) << "***************print inputs begin***************";
  for (auto kk : kernel_tensors) {
    MS_LOG(ERROR) << kk.first;
  }
  MS_LOG(ERROR) << "***************print inputs end***************";
  MS_LOG(ERROR) << "***************Print device cache begin***************";
  PrintCache(device_cache_);
  MS_LOG(ERROR) << "***************Print device cache end***************";
  MS_LOG(ERROR) << "***************Print host cache begin***************";
  PrintCache(host_cache_);
  MS_LOG(ERROR) << "***************Print host cache end***************";
  for (auto kernel_tensor_info : kernel_tensors) {
    KernelTensorPtr kernel_tensor = kernel_tensor_info.first;
    size_t next_use_idx = kernel_tensor_info.second;
    auto it = std::find_if(device_cache_.begin(), device_cache_.end(), [&kernel_tensor](const TensorInfo &info) {
      return info.kernel_tensor.get() == kernel_tensor.get();
    });
    auto it_host = std::find_if(host_cache_.begin(), host_cache_.end(), [&kernel_tensor](const TensorInfo &info) {
      return info.kernel_tensor.get() == kernel_tensor.get();
    });
    if (it != device_cache_.end()) {
      // Todo simplify
      if (it->status == TensorStatus::kReady) {
        TensorInfo new_tensor_info(kernel_tensor, next_use_idx, false, TensorStatus::kReady);
        if (next_use_idx == SIZE_MAX) {
          new_tensor_info.next_use_idx = idx;
          new_tensor_info.need_free = true;
        }
        device_cache_.erase(it);
        device_cache_.insert(new_tensor_info);
      } else if (it->status == TensorStatus::kCopyingToDevice) {
        auto action =
          std::make_shared<RemoteAction>(RemoteMemEventType::kWaitEvent, kernel_tensor, kernel_tensor->stream_id());
        (void)MemActionMgr::GetInstance().CreatRemoteEvents(RemoteActionPtrList{action}, device_context);
        TensorInfo new_tensor_info(kernel_tensor, next_use_idx, false, TensorStatus::kReady);
        if (next_use_idx == SIZE_MAX) {
          new_tensor_info.next_use_idx = idx;
          new_tensor_info.need_free = true;
        }
        device_cache_.erase(it);
        device_cache_.insert(new_tensor_info);
      }
    } else if (it_host != host_cache_.end()) {
      //
      MS_EXCEPTION(RuntimeError) << "CopyToDevice Error: can't find kernel tensor in device_cache, memory not enough";
    } else {
      // Todo insert to device
      TensorInfo new_info(kernel_tensor, next_use_idx, false, TensorStatus::kReady);
      if (next_use_idx == SIZE_MAX) {
        new_info.next_use_idx = idx;
        new_info.need_free = true;
      }
      device_cache_.insert(new_info);
    }
  }
  MS_LOG(ERROR) << "***************CheckInputsAvailable end***************";
}

KernelTensorPtrPairList MemCountedCache::CheckOutputsEnough(
  size_t idx, const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors,
  const device::DeviceContext *device_context) {
  MS_LOG(ERROR) << "***************CheckOutputsEnough***************" << idx;
  MS_LOG(ERROR) << "***************Print device cache begin***************";
  PrintCache(device_cache_);
  MS_LOG(ERROR) << "***************Print device cache end***************";
  MS_LOG(ERROR) << "***************Print host cache begin***************";
  PrintCache(host_cache_);
  MS_LOG(ERROR) << "***************Print host cache end***************";
  size_t device_available_size = GetDeviceAvailableMemSize();
  size_t total_output_size = 0;
  KernelTensorPtrPairList ret;
  for (auto kernel_tensor_info : kernel_tensors) {
    size_t cur_output_size = kernel_tensor_info.first->GetSize();
    total_output_size += cur_output_size;
  }
  if (device_available_size >= total_output_size) {
    return ret;
  }

  ret = Offload(idx + 1, total_output_size);
  
  // MS_LOG(ERROR) << "***************CheckOutputsEnough end***************";
  return ret;
}

void MemCountedCache::CleanExpiredDeviceTensors(size_t current_idx) {
  KernelTensorPtrList expired_kernel_tensors;
  for (auto it = device_cache_.begin(); it != device_cache_.end();) {
    if (it->next_use_idx > current_idx) {
      break;
    }

    if ((it->next_use_idx == current_idx && it->need_free) || it->next_use_idx < current_idx) {
      MS_LOG(ERROR) << "Clean expired data: " << it->kernel_tensor;
      (void)expired_kernel_tensors.emplace_back(it->kernel_tensor);
      it = device_cache_.erase(it);
    } else {
      ++it;
    }
  }
  if (!expired_kernel_tensors.empty()) {
    MemUseAnalyzer::GetInstance().FreeKernelTensors(expired_kernel_tensors);
  }
}

void MemCountedCache::InsertNewTensorsToDevice(
  size_t idx, const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors_info) {
  for (auto &kernel_tensor_info : kernel_tensors_info) {
    TensorInfo info(kernel_tensor_info.first, kernel_tensor_info.second, false, TensorStatus::kReady);
    if (kernel_tensor_info.second == SIZE_MAX) {
      info.next_use_idx = idx;
      info.need_free = true;
    }
    device_cache_.insert(info);
  }
}

KernelTensorPtrPairList MemCountedCache::LoadAllWithinHorizon(size_t current_idx, size_t horizon, uint32_t stream_id,
                                                              const device::DeviceContext *device_context) {
  MS_LOG(ERROR) << "***************LoadAllWithinHorizon begin***************";
  RemoteActionPtrList host_to_device_actions;
  std::vector<size_t> idx_list;
  for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
    if (it->next_use_idx > current_idx + horizon) {
      break;
    }
    // Todo when idx == cur_idx  + 1 and tensor status not ready
    // Todo judge if tensor status is ready
    if (it->status != TensorStatus::kReady) {
      continue;
    }
    auto action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kHostToDevice, it->kernel_tensor, to_device_stream_);
    host_to_device_actions.emplace_back(action);
    idx_list.emplace_back(it->next_use_idx);
  }
  KernelTensorPtrPairList kernel_tensor_pair_list;
  if (!host_to_device_actions.empty()) {
    auto record_wait_action =
      std::make_shared<RemoteAction>(RemoteMemEventType::kRecordWaitPairEvent, nullptr, stream_id, to_device_stream_);
    host_to_device_actions.insert(host_to_device_actions.begin(), record_wait_action);
    kernel_tensor_pair_list = MemActionMgr::GetInstance().CreatRemoteEvents(host_to_device_actions, device_context);
    RemoteActionPtrList record_action_list;
    auto idx_iter = idx_list.begin();
    for (const auto &kernel_tensor_pair : kernel_tensor_pair_list) {
      UpdateTensorStatus(kernel_tensor_pair.first, RemoteMemEventType::kHostToDevice);
      auto record_action =
        std::make_shared<RemoteAction>(RemoteMemEventType::kRecordEvent, kernel_tensor_pair.second, to_device_stream_);
      record_action_list.emplace_back(record_action);
      TensorInfo new_tensor_info(kernel_tensor_pair.second, *idx_iter, false, TensorStatus::kCopyingToDevice);
      device_cache_.insert(new_tensor_info);
    }
    (void)MemActionMgr::GetInstance().CreatRemoteEvents(record_action_list, device_context);
  }
  MS_LOG(ERROR) << "***************LoadAllWithinHorizon end***************";
  return kernel_tensor_pair_list;
}

KernelTensorPtrPairList MemCountedCache::OffloadAndPrefetchTensors(size_t current_idx, size_t horizon,
                                                                   uint32_t stream_id, size_t need_load_size,
                                                                   size_t available_mem,
                                                                   const device::DeviceContext *device_context) {
  // MS_LOG(ERROR) << "***************OffloadAndPrefetchTensors begin***************";
  // RemoteActionPtrList device_to_host_actions;
  // RemoteActionPtrList host_to_device_actions;
  KernelTensorPtrPairList result;
  // size_t need_offload_size = need_load_size - available_mem;
  // size_t has_offload_size = 0;
  // std::vector<size_t> next_use_idx_list;
  // (void)GetAvailableMemSize();
  // // result = Offload(idx + horizon +, need_load_size, )

  // (void)GetAvailableMemSize();

  // auto kernel_pairs = LoadAllWithinHorizon(current_idx, horizon, stream_id, device_context);
  // result.insert(result.end(), kernel_pairs.begin(), kernel_pairs.end());

  // MS_LOG(ERROR) << "***************OffloadAndPrefetchTensors end***************";
  return result;
}

KernelTensorPtrPairList MemCountedCache::ProcessOutput(
  const device::DeviceContext *device_context, uint32_t stream_id, size_t idx,
  const std::vector<std::pair<KernelTensorPtr, size_t>> &kernel_tensors_info) {
  MS_LOG(ERROR) << "***************ProcessOutput***************" << idx;
  MS_LOG(ERROR) << "***************print output begin***************";
  for (const auto &oo : kernel_tensors_info) {
    MS_LOG(ERROR) << oo.first;
  }
  MS_LOG(ERROR) << "***************print output end***************";
  InsertNewTensorsToDevice(idx, kernel_tensors_info);
  CleanExpiredDeviceTensors(idx);
  MS_LOG(ERROR) << "***************Print device cache begin***************";
  PrintCache(device_cache_);
  MS_LOG(ERROR) << "***************Print device cache end***************";
  MS_LOG(ERROR) << "***************Print host cache begin***************";
  PrintCache(host_cache_);
  MS_LOG(ERROR) << "***************Print host cache end***************";

  constexpr size_t horizon = 1;

  size_t total_load_size = 0;
  for (auto it = host_cache_.begin(); it != host_cache_.end(); ++it) {
    if (it->next_use_idx > idx + horizon) {
      break;
    }
    if (it->status != TensorStatus::kReady) {
      continue;
    }
    size_t cur_tensor_size = it->kernel_tensor.GetSize();
    total_load_size += cur_tensor_size;
  }

  size_t device_available_size = GetDeviceAvailableMemSize();
  if (total_load_size <= device_available_size) {
    return LoadAllWithinHorizon(idx, horizon, stream_id, device_context);
  }
  KernelTensorPtrPairList ret = Offload(idx + horizon + 1, total_load_size);
  auto load_pairs = LoadAllWithinHorizon(idx, horizon, stream_id, device_context);
  ret.insert(ret.end(), load_pairs.begin(), load_pairs.end());
  return ret;
}

void MemCountedCache::UpdateTensorStatus(const KernelTensorPtr &kernel_tensor, RemoteMemEventType event_type) {
  if (event_type == RemoteMemEventType::kDeviceToHost) {
    auto it = std::find_if(device_cache_.begin(), device_cache_.end(), [&kernel_tensor](const TensorInfo &info) {
      return info.kernel_tensor.get() == kernel_tensor.get();
    });
    if (it != device_cache_.end()) {
      device_cache_.erase(it);
    }
  }

  if (event_type == RemoteMemEventType::kHostToDevice) {
    auto it = std::find_if(host_cache_.begin(), host_cache_.end(), [&kernel_tensor](const TensorInfo &info) {
      return info.kernel_tensor.get() == kernel_tensor.get();
    });
    if (it != host_cache_.end()) {
      host_cache_.erase(it);
    }
  }
}

}  // namespace runtime
}  // namespace mindspore
