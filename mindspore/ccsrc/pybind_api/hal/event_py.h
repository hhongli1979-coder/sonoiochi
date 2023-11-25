/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_EVENT_PY_H
#define MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_EVENT_PY_H
#include "pipeline/hal/stream_py.h"
#include "ir/device_event.h"

namespace mindspore {
class EventPy;
using EventPyPtr = std::shared_ptr<EventPy>;

class EventPy {
 public:
  EventPy() = default;
  EventPy(const bool &enable_timing, const bool &blocking, const bool &interprocess)
      : enable_timing_(enable_timing), blocking_(blocking), interprocess_(interprocess) {}
  ~EventPy() = default;

  void Record(const StreamPyPtr &stream);

  bool Query();

  void Synchronize();

  void Wait(const StreamPyPtr &stream);

  float ElapsedTime(const EventPyPtr &other_event);

  std::shared_ptr<DeviceEvent> event() { return event_; }

 private:
  void CreateEvent(const StreamPyPtr &stream);

  void DispatchRecordEventTask(const StreamPyPtr &stream);
  void DispatchWaitEventTask(const StreamPyPtr &stream);

  bool enable_timing_{false};
  bool blocking_{false};
  bool interprocess_{false};
  bool is_created_{false};
  std::shared_ptr<DeviceEvent> event_;
};

}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_EVENT_PY_H
