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
#include "pybind_api/hal/event_py.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_context.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
void EventPy::CreateEvent(const StreamPyPtr &stream) {
  MS_EXCEPTION_IF_NULL(stream);

  // TODO(zpc) device_ctx mod
  event_ = stream->device_ctx()->device_res_manager_->CreateEvent();
}

void EventPy::DispatchRecordEventTask(const StreamPyPtr &stream) {
  // TODO(zpc) add EventMgr
  EventMgr::GetInstance().IncreaseUnrecordedCnt(event_);

  DispatchOp(std::make_shared<PassthroughFrontendTask>([stream, event_]() {
    runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(std::make_shared<PassthroughDeviceTask>([stream, event_]() {
      EventMgr::GetInstance().DecreaseUnrecordedCnt(event_);

      // TODO(zpc) event confirm
      event_.Record(stream);
    };))
  };));
}

void EventPy::Record(const StreamPyPtr &stream) {
  MS_EXCEPTION_IF_NULL(stream);

  if (!is_create_) {
    CreateEvent(stream);
  }

  DispatchRecordEventTask(stream);
}

void EventPy::DispatchWaitEventTask(const StreamPyPtr &stream) {
  DispatchOp(std::make_shared<PassthroughFrontendTask>([stream, event_]() {
    runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(std::make_shared<PassthroughDeviceTask>([stream, event_]() {
      // TODO(zpc) event confirm
      event_.Wait(stream);
    };))
  };));
}

void EventPy::Wait(const StreamPyPtr &stream) {
  if (!is_create_) {
    return;
  }
  DispatchWaitEventTask(stream);
}

void EventPy::Synchronize() {
  if (!is_create_) {
    return;
  }
  runtime::OpExecutor::GetInstance().WaitAll();
  // TODO(zpc) event confirm
  event_.SyncEvent();
}

float ElapsedTime(const EventPyPtr &other_event) {
  runtime::OpExecutor::GetInstance().WaitAll();

  float elapsed_time = 0;
  //  TODO(zpc) GPU raise error, Ascend sync when event not finish
  // Sync ?
  event_.ElapsedTime(elapsed_time, other_event->event());
}

bool EventPy::Query() {
  if (!is_create_) {
    return true;
  }

  // TODO(zpc) add EventMgr
  if (!EventMgr::GetInstance().IsEventRecorded(event_)) {
    return false;
  }

  // TODO(zpc) event confirm
  return event_.Query();
}

EventPy(const bool &enable_timing, const bool &blocking, const bool &interprocess)
    : enable_timing_(enable_timing), blocking_(blocking), interprocess_(interprocess) {}

void RegEvent(const py::module *m) {
  (void)py::class_<EventPy, std::shared_ptr<EventPy>>(*m, "Event")
    .def(py::init([](const bool &enable_timing, const bool &blocking, const bool &interprocess) {
           return std::make_shared<EventPy>(enable_timing, blocking, interprocess);
         }),
         py::arg("enable_timing"), py::arg("blocking"), py::arg("interprocess"))
    .def("query", EventPy::Query)
    .def("synchronize", EventPy::Synchronize)
    .def("query", EventPy::Query)
    .def("wait", EventPy::Wait)
    .def("record", EventPy::Record)
    .def("elapsed_time", EventPy::ElapsedTime);
}
}  // namespace mindspore
