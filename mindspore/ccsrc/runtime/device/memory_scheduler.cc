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

#include "runtime/device/memory_scheduler.h"
#include <algorithm>
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
void MemScheduler::Clear() {
  if (mem_handler_ == nullptr) {
    return;
  }
  for (auto &item : high_priority_device_ptr_) {
    mem_handler_->FreeDevice(item.second);
  }
  high_priority_device_ptr_.clear();
}

bool MemScheduler::IsHighPriorityMem(const void *key) {
  auto iter = mem_priority_.find(key);
  if (iter != mem_priority_.end()) {
    return iter->second == kMemPriorityHigh;
  }
  return false;
}

void MemScheduler::SetMemPriority(const void *key, MemPriority priority) { mem_priority_[key] = priority; }

void MemScheduler::Record(const void *key, const EventType &event_type, size_t mem_size) {
  if (key == nullptr) {
    return;
  }
  auto event = std::make_shared<Event>(event_type, compute_index_);
  event->mem_size = mem_size;
  event->key = key;
  mem_events_[key].emplace_back(event);
}

void MemScheduler::Init(const void *key, void *host_ptr, size_t mem_size, MemPriority priority) {
  if (need_record_event_) {
    mem_priority_[key] = priority;
    Record(key, kInit, mem_size);
  } else {
    init_host_ptr_[key] = host_ptr;
  }
}

void *MemScheduler::GetOrMalloc(const void *key, size_t mem_size, MemPriority priority) {
  if (need_record_event_) {
    if (mem_priority_.find(key) == mem_priority_.end()) {
      mem_priority_[key] = priority;
      Record(key, kMalloc, mem_size);
    }
    Record(key, kGet, mem_size);
    return nullptr;
  }
  if (!has_compute_mem_events_) {
    return nullptr;
  }
  auto iter = mem_result_.find(key);
  if (iter != mem_result_.end()) {
    auto ptr = iter->second;
    MS_EXCEPTION_IF_NULL(ptr);
    return ptr;
  } else {
    MS_LOG_EXCEPTION << "Mem extender get nullptr result!";
  }
}

void MemScheduler::ClearLowPriorityMem() {
  for (const auto &event_device_ptr : mem_result_) {
    const auto device_ptr = event_device_ptr.second;
    if (device_ptr != nullptr) {
      mem_handler_->FreeDevice(device_ptr);
    }
  }
  mem_result_.clear();
  high_priority_device_ptr_.clear();
  for (const auto &event_host_ptr : swap_host_ptr_) {
    const auto host_ptr = event_host_ptr.second;
    if (host_ptr != nullptr) {
      mem_handler_->FreeHost(host_ptr);
    }
  }
  swap_host_ptr_.clear();
}

void MemScheduler::AddContinuousMemInfo(bool is_input, size_t compute_index, size_t total_size,
                                        const std::vector<size_t> &align_size_list,
                                        const std::vector<void *> &address_key_list) {
  const auto &align_size_list_ptr = std::make_shared<const std::vector<size_t>>(align_size_list);
  const auto &device_ptr = std::make_shared<std::vector<void *>>();
  const auto &earilest_allocated_index = std::make_shared<size_t>(compute_index);
  for (size_t i = 0; i < address_key_list.size(); i += 1) {
    auto key = address_key_list[i];
    MS_EXCEPTION_IF_NULL(key);
    ContinuousMemInfo continuous_mem_info{is_input, i, compute_index, total_size, earilest_allocated_index,
                                          align_size_list_ptr, device_ptr};
    (void)continuous_mem_info_.emplace(key, std::move(continuous_mem_info));
  }
}

bool MemScheduler::PreCompute(void *stream) {
  if (!has_compute_mem_events_) {
    return true;
  }
  MS_EXCEPTION_IF_NULL(mem_handler_);
  if (pre_compute_events_.size() <= compute_index_) {
    MS_LOG_EXCEPTION << "Index out of pre event range, index:" << compute_index_
                     << ", event size:" << pre_compute_events_.size();
  }
  auto &events = pre_compute_events_[compute_index_];
  for (auto &event : events) {
    MS_EXCEPTION_IF_NULL(event);
    MS_LOG(DEBUG) << "Pre compute " << compute_index_ << ": " << event->key << " v " << event->type;
    const bool is_high_priority = IsHighPriorityMem(event->key);
    if (event->type == kInit || event->type == kMalloc) {
      auto iter = high_priority_device_ptr_.find(event->key);
      if (is_high_priority && iter != high_priority_device_ptr_.end()) {
        if (iter->second != nullptr){
          mem_result_[event->key] = iter->second;
        }
        continue;
      }
      void *device_ptr = nullptr;
      if (event->is_contiuous_mem) {
        const auto &continuous_mem_iter = continuous_mem_info_.find(event->key);
        if (continuous_mem_iter == continuous_mem_info_.end()) {
          MS_LOG(EXCEPTION) << "Can not find continuous memory info for continuous memory event, key: " << event->key
                            << ", type: " << event->type;
        }
        const auto &continuous_mem_info = continuous_mem_iter->second;
        if (continuous_mem_info.device_ptr->empty()) {
          *continuous_mem_info.device_ptr =
            mem_handler_->MallocContinuousMemFromMemPool(continuous_mem_info.total_size, *continuous_mem_info.align_size_list);
          if (continuous_mem_info.device_ptr->empty()) {
            return false;
          }
        }
        device_ptr = continuous_mem_info.device_ptr->at(continuous_mem_info.index);
      } else {
        device_ptr = mem_handler_->MallocDevice(event->mem_size);
      }
      if (device_ptr == nullptr) {
        return false;
      }
      if (event->type == kInit) {
        auto host_ptr = init_host_ptr_[event->key];
        MS_EXCEPTION_IF_NULL(host_ptr);
        mem_handler_->SwapIn(host_ptr, device_ptr, event->mem_size, stream);
      }
      mem_result_[event->key] = device_ptr;
      if (is_high_priority) {
        high_priority_device_ptr_[event->key] = device_ptr;
      }
    } else if (event->type == kSwapIn) {
      if (mem_result_.find(event->key) != mem_result_.end()) {
        continue;
      }
      bool from_init = true;
      auto host_ptr = init_host_ptr_[event->key];
      if (host_ptr == nullptr) {
        host_ptr = swap_host_ptr_[event->key];
        from_init = false;
      }
      MS_EXCEPTION_IF_NULL(host_ptr);
      void *device_ptr = nullptr;
      if (event->is_contiuous_mem) {
        const auto &continuous_mem_iter = continuous_mem_info_.find(event->key);
        if (continuous_mem_iter == continuous_mem_info_.end()) {
          MS_LOG(EXCEPTION) << "Can not find continuous memory info for continuous memory event, key: " << event->key
                            << ", type: " << event->type;
        }
        const auto &continuous_mem_info = continuous_mem_iter->second;
        if (continuous_mem_info.device_ptr->empty()) {
          *continuous_mem_info.device_ptr =
                  mem_handler_->MallocContinuousMemFromMemPool(continuous_mem_info.total_size, *continuous_mem_info.align_size_list);
          if (continuous_mem_info.device_ptr->empty()) {
            return false;
          }
        }
        device_ptr = continuous_mem_info.device_ptr->at(continuous_mem_info.index);
      } else {
        device_ptr = mem_handler_->MallocDevice(event->mem_size);
      }
      if (device_ptr == nullptr) {
        return false;
      }
      mem_handler_->SwapIn(host_ptr, device_ptr, event->mem_size, stream);
      mem_result_[event->key] = device_ptr;
      if (is_high_priority) {
        high_priority_device_ptr_[event->key] = device_ptr;
      }
      if (!from_init) {
        mem_handler_->FreeHost(host_ptr);
        (void)swap_host_ptr_.erase(event->key);
      }
    }
  }
  return true;
}

bool MemScheduler::PostCompute(void *stream) {
  if (!has_compute_mem_events_) {
    ++compute_index_;
    return true;
  }
  MS_EXCEPTION_IF_NULL(mem_handler_);
  if (post_compute_events_.size() <= compute_index_) {
    MS_LOG_EXCEPTION << "Index out of post event range, index:" << compute_index_
                     << ", event size:" << post_compute_events_.size();
  }
  auto &events = post_compute_events_[compute_index_];
  for (auto &event : events) {
    MS_EXCEPTION_IF_NULL(event);
    MS_LOG(DEBUG) << "Post compute " << compute_index_ << ": " << event->key << " v " << event->type;
    if (event->type == kFree) {
      auto ptr = mem_result_[event->key];
      if (ptr == nullptr) {
        return false;
      }
      mem_handler_->FreeDevice(ptr);
      (void)mem_result_.erase(event->key);
    } else if (event->type == kSwapOut) {
      auto device_ptr = mem_result_[event->key];
      if (device_ptr == nullptr) {
        return false;
      }
      auto host_ptr = init_host_ptr_[event->key];
      if (host_ptr == nullptr) {
        host_ptr = mem_handler_->MallocHost(event->mem_size);
        swap_host_ptr_[event->key] = host_ptr;
      }
      MS_EXCEPTION_IF_NULL(host_ptr);
      mem_handler_->SwapOut(device_ptr, host_ptr, event->mem_size, stream);
      mem_handler_->FreeDevice(device_ptr);
      (void)mem_result_.erase(event->key);
      if (IsHighPriorityMem(event->key)) {
        high_priority_device_ptr_[event->key] = nullptr;
      }
    }
  }
  ++compute_index_;
  return true;
}

void MemScheduler::OptMemUsage() {
  if (optimized_) {
    return;
  }
  AdjustFirstEventIndex();
  CountMemUsage();
  CheckMemSize();
  if (need_swap_) {
    GenEventSpan();
    GenSwapEventSet();
  }
  GenComputeMemEvents();
  has_compute_mem_events_ = true;
}

void MemScheduler::CountMemUsage() {
  if (!min_mem_used_.empty()) {
    return;
  }
  if (mem_events_.empty() || execution_kernels_num_ == 0) {
    return;
  }
  min_mem_used_.resize(execution_kernels_num_, 0);
  std::vector<size_t> total_mem_used(execution_kernels_num_, 0);
  size_t high_priority_mem_size = 0;
  std::map<size_t, std::pair<size_t, size_t>> continuous_mem_start_size;
  for (auto &item : mem_events_) {
    auto &mem_events = item.second;
    if (mem_events.empty()) {
      continue;
    }
    auto first_event = mem_events[0];
    const bool is_high_priority = IsHighPriorityMem(item.first);
    const auto &iter = continuous_mem_info_.find(item.first);
    if (is_high_priority) {
      high_priority_mem_size += first_event->mem_size;
    } else if (iter != continuous_mem_info_.end() && iter->second.is_input) {
      const auto &continuous_mem_info = iter->second;
      auto record_iter = continuous_mem_start_size.find(continuous_mem_info.index);
      if (record_iter == continuous_mem_start_size.end()) {
        continuous_mem_start_size[continuous_mem_info.index] = std::make_pair(first_event->index, continuous_mem_info.total_size);
      } else if (continuous_mem_info.index < record_iter->second.first) {
        record_iter->second.first = first_event->index;
      }
      auto last_event = mem_events[mem_events.size() - 1];
      const size_t single_size = continuous_mem_info.align_size_list->at(continuous_mem_info.index);
      for (size_t start_index = continuous_mem_info.index + 1; start_index <= last_event->index; ++start_index) {
        total_mem_used[start_index] += single_size;
      }
    } else {
      auto last_event = mem_events[mem_events.size() - 1];
      for (size_t start_index = first_event->index; start_index <= last_event->index; ++start_index) {
        total_mem_used[start_index] += first_event->mem_size;
      }
    }
    for (const auto &continuous_mem : continuous_mem_start_size) {
      const auto earliest_allocated_index = continuous_mem.second.first;
      const auto continuous_mem_compute_index = continuous_mem.first;
      const auto total_mem_size = continuous_mem.second.second;
      for (size_t start_index = earliest_allocated_index; start_index <= continuous_mem_compute_index; ++start_index) {
        total_mem_used[start_index] += total_mem_size;
      }
    }

    // Calculate the minimum mem size for launching kernel.
    for (const auto &event : mem_events) {
      MS_EXCEPTION_IF_NULL(event);
      if (event->type != kGet) {
        continue;
      }
      min_mem_used_[event->index] += first_event->mem_size;
    }
  }
  min_mem_needed_ = *(std::max_element(min_mem_used_.begin(), min_mem_used_.end()));
  mem_used_without_swap_ = (*(std::max_element(total_mem_used.begin(), total_mem_used.end())) + high_priority_mem_size);
}

void MemScheduler::CheckMemSize() {
  MS_EXCEPTION_IF_NULL(mem_handler_);
  auto available_mem_size = mem_handler_->GetAvailableMemSize();
  if (available_mem_size < min_mem_needed_) {
    MS_LOG(EXCEPTION) << "Out of memory, as available mem size is " << available_mem_size
                      << " while graph needs at least " << min_mem_needed_;
  }
  const auto threshold = available_mem_size * mem_used_factor_;
  if (mem_used_without_swap_ > threshold) {
    need_swap_ = true;
  }
  MS_LOG(INFO) << "Available mem size: " << available_mem_size << ", graph needs mem size: " << mem_used_without_swap_
               << " without swap, and needs at least " << min_mem_needed_ << " with swap.";
}

void MemScheduler::GenEventSpan() {
  if (!event_span_.empty()) {
    return;
  }
  for (auto &item : mem_events_) {
    auto &tensor_events = item.second;
    if (tensor_events.size() < 2) {
      continue;
    }
    const bool is_high_priority = IsHighPriorityMem(tensor_events[0]->key);
    for (size_t event_index = 1; event_index < tensor_events.size(); ++event_index) {
      auto &event = tensor_events[event_index];
      MS_EXCEPTION_IF_NULL(event);
      if (event->type != kGet) {
        MS_LOG(EXCEPTION) << "Events should be Get except first event";
      }
      size_t span = 0;
      if (event_index == 1 && is_high_priority) {
        const auto &last_event = tensor_events[tensor_events.size() - 1];
        span = event->index + execution_kernels_num_ - last_event->index;
      } else {
        span = event->index - tensor_events[event_index - 1]->index;
      }
      if (span > 1) {
        const auto &iter = continuous_mem_info_.find(item.first);
        size_t total_size = 0;
        if (iter != continuous_mem_info_.end() && iter->second.index == event->index && iter->second.is_input) {
          total_size = iter->second.total_size;
        } else {
          total_size = event->mem_size;
        }
        const size_t span_mul_size = (span - 1) * total_size;
        (void)event_span_.emplace(std::make_pair(span_mul_size, std::make_tuple(event, span, total_size)));
      }
    }
  }
}

void MemScheduler::GenSwapEventSet() {
  MS_EXCEPTION_IF_NULL(mem_handler_);
  auto available_mem_size = mem_handler_->GetAvailableMemSize();
  auto threshold = available_mem_size * mem_used_factor_;
  swap_events_.clear();
  std::vector<size_t> cur_mem_used(min_mem_used_.begin(), min_mem_used_.end());
  for (const auto &iter : event_span_) {
    const auto span = std::get<1>(iter.second);
    const auto &event = std::get<0>(iter.second);
    const auto mem_size = std::get<2>(iter.second);
    auto start_index = ((execution_kernels_num_ + event->index - span) % execution_kernels_num_) + 1;
    bool revert = false;
    size_t cur_index = start_index;
    while (cur_index != event->index) {
      cur_mem_used[cur_index] += mem_size;
      if (cur_mem_used[cur_index] > threshold) {
        revert = true;
      }
      cur_index += 1;
      if (cur_index >= execution_kernels_num_) {
        cur_index = 0;
      }
    }
    if (revert) {
      cur_index = start_index;
      while (cur_index != event->index) {
        cur_mem_used[cur_index] -= mem_size;
        cur_index += 1;
        if (cur_index >= execution_kernels_num_) {
          cur_index = 0;
        }
      }
      swap_events_.emplace(event);
    }
  }
}

void MemScheduler::GenComputeMemEvents() {
  pre_compute_events_.clear();
  post_compute_events_.clear();
  pre_compute_events_.resize(execution_kernels_num_);
  post_compute_events_.resize(execution_kernels_num_);
  for (auto &item : mem_events_) {
    auto &mem_events = item.second;
    if (mem_events.empty()) {
      continue;
    }
    auto first_event = mem_events[0];
    MS_EXCEPTION_IF_NULL(first_event);
    // No need to generate events for memory that has only one event, which means it is never used by any kernels
    if (mem_events.size() <= 1) {
      continue;
    }
    const bool is_high_priority = IsHighPriorityMem(item.first);
    const auto &second_event = mem_events[1];
    MS_EXCEPTION_IF_NULL(second_event);
    const auto &continuous_mem_iter = continuous_mem_info_.find(item.first);
    const bool is_continuous_mem_key = continuous_mem_iter != continuous_mem_info_.end();
    std::shared_ptr<Event> last_allocate_event_before_continuous_mem = nullptr;
    if (is_continuous_mem_key) {
      last_allocate_event_before_continuous_mem = first_event;
      const size_t continuous_mem_kernel_index = continuous_mem_iter->second.index;
      for (size_t event_index = mem_events.size() - 1; event_index >= 0; event_index -= 1) {
        const auto &event = mem_events[event_index];
        MS_EXCEPTION_IF_NULL(event);
        if (swap_events_.find(event) != swap_events_.end() && event_index <= continuous_mem_kernel_index) {
          last_allocate_event_before_continuous_mem = event;
          break;
        }
      }
      if (last_allocate_event_before_continuous_mem->index == first_event->index) {
        first_event->is_contiuous_mem = true;
      }
    }
    // If high priority memory is not swapped out before the second event, it should be initialized or allocated at 0
    // compute index to keep memory usage of all steps' same. Otherwise, it can be initialized or allocated util first
    // Get event, which is second event.
    if (is_high_priority && swap_events_.find(second_event) != swap_events_.end()) {
      first_event->index = second_event->index;
    }
    if ((first_event->type == kInit || first_event->type == kMalloc) && first_event->index < execution_kernels_num_) {
      pre_compute_events_[first_event->index].emplace_back(first_event);
    } else {
      MS_LOG_EXCEPTION << "First event should be init or malloc!";
    }

    auto &last_event = mem_events[mem_events.size() - 1];
    size_t pre_index = is_high_priority ? last_event->index : first_event->index;
    for (size_t i = 1; i < mem_events.size(); ++i) {
      auto &event = mem_events[i];
      MS_EXCEPTION_IF_NULL(event);
      const auto &iter = continuous_mem_info_.find(item.first);
      if (iter != continuous_mem_info_.end() && iter->second.index)
      if (need_swap_ && swap_events_.find(event) != swap_events_.end()) {
        auto swap_out_event = std::make_shared<Event>(kSwapOut, pre_index);
        swap_out_event->key = item.first;
        swap_out_event->mem_size = first_event->mem_size;
        post_compute_events_[pre_index].emplace_back(swap_out_event);
        auto swap_in_event = std::make_shared<Event>(kSwapIn, event->index);
        swap_in_event->key = item.first;
        swap_in_event->mem_size = first_event->mem_size;
        if (last_allocate_event_before_continuous_mem == event) {
          swap_in_event->is_contiuous_mem = true;
        }
        (void)pre_compute_events_[event->index].emplace_back(swap_in_event);
      }
      if (event->index < pre_compute_events_.size()) {
        (void)pre_compute_events_[event->index].emplace_back(event);
      }
      pre_index = event->index;
    }
    if (!is_high_priority) {
      GenFreeEvent(last_event);
    }
  }
}

void MemScheduler::AdjustFirstEventIndex() {
  for (const auto &item : mem_events_) {
    const auto &mem_events = item.second;
    auto &first_event = mem_events[0];
    MS_EXCEPTION_IF_NULL(first_event);
    const bool is_high_priority = IsHighPriorityMem(first_event->key);
    if (first_event->type == kMalloc && is_high_priority) {
      first_event->index = 0;
    } else if (first_event->type == kInit && !is_high_priority) {
      if (mem_events.size() <= 1) {
        continue;
      }
      const auto &second_event = mem_events[1];
      MS_EXCEPTION_IF_NULL(second_event);
      first_event->index = second_event->index;
    }
  }
}

void MemScheduler::GenFreeEvent(const std::shared_ptr<Event> &last_event) {
  MS_EXCEPTION_IF_NULL(last_event);
  auto free_event = std::make_shared<Event>(kFree, last_event->index);
  free_event->key = last_event->key;
  if (last_event->index < post_compute_events_.size()) {
    (void)post_compute_events_[last_event->index].emplace_back(free_event);
  }
}
}  // namespace device
}  // namespace mindspore
