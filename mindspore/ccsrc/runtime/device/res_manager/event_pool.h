/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_MULTI_STREAM_CONTROLLER_HEADER_H
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_MULTI_STREAM_CONTROLLER_HEADER_H

#include <cstdint>

#include <functional>
#include <list>
#include <memory>
#include <mutex>

#include "async/spinlock.h"
// #include "include/backend/mem_reuse/mem_pool_util.h"
#include "ir/device_event.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace device {
// Event pool recycled with ref count, pool will reuse event when cannot create more events.
class RES_EXPORT EventPool {
 public:
  explicit EventPool(std::function<DeviceEventPtr(void)> event_creator) : event_creator_(std::move(event_creator)) {}
  ~EventPool() {
    std::unique_lock<SpinLock> lock(lock_);
    expired_ = true;
    events_.clear();
    cached_events_.clear();
  }

  EventPool() = delete;
  EventPool(const EventPool &) = delete;
  EventPool &operator=(const EventPool &) = delete;

  // Get event from pool, event was wrapper by shared_ptr.
  DeviceEventPtr Get() {
    MS_LOG(DEBUG) << "Event pool get start.";
    std::unique_lock<SpinLock> lock(lock_);
    DeviceEvent *event = nullptr;
    // Try to create event firstly before reached core size.
    if (size_ < core_size_) {
      auto created_event = event_creator_();
      if (created_event != nullptr && created_event->IsReady()) {
        cached_events_.push_back(created_event);
        size_++;
        event = created_event.get();
      } else {
        core_size_ = size_;
      }
    }
    // Try to reuse event.
    if (event == nullptr) {
      auto iter = events_.begin();
      while (iter != events_.end()) {
        auto event_in_list = *iter;
        if (event_in_list == nullptr) {
          MS_LOG(INTERNAL_EXCEPTION) << "exception : event in list is nullptr, events_ size : " << events_.size()
                                     << ".";
        }
        if (event_in_list->QueryEvent()) {
          event = event_in_list;
          events_.erase(iter);
          break;
        }
        iter++;
      }
    }
    // Reuse failed, try to create more event.
    if (event == nullptr) {
      auto created_event = event_creator_();
      if (created_event != nullptr && created_event->IsReady()) {
        cached_events_.push_back(created_event);
        event = created_event.get();
        size_++;
      } else {
        MS_LOG(INTERNAL_EXCEPTION) << "Get event failed.";
      }
    }
    MS_LOG(DEBUG) << "Get event, events_ size : " << events_.size() << ", event : " << event << ".";

    auto event_ptr = std::shared_ptr<DeviceEvent>(event, [&](DeviceEvent *e) {
      std::unique_lock<SpinLock> lock(lock_);
      if (!expired_) {
        MS_LOG(DEBUG) << "Return event : " << e << ".";
        events_.push_back(e);
      } else {
        MS_LOG(DEBUG) << "Return event : " << e << "failed.";
      }
    });
    return event_ptr;
  }

 private:
  SpinLock lock_;
  bool expired_{false};
  // Pool will just create event before reach core size, use half of size limits as core size.
  size_t core_size_{32768};
  size_t size_{0};
  std::function<DeviceEventPtr(void)> event_creator_;
  std::list<DeviceEvent *> events_;
  // cached_events_ hold shared ptr of event, since device res manager return a smart pointer.
  std::list<DeviceEventPtr> cached_events_;
};
using EventPoolPtr = std::shared_ptr<EventPool>;
}  // namespace device
}  // namespace mindspore
#endif
