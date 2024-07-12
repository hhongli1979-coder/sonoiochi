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

#include "pybind_api/hal/comm_handle_py.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pipeline/task/device_task.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_context.h"
#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "pipeline/pynative/pynative_utils.h"
#include "runtime/device/multi_stream_controller.h"

namespace mindspore {
namespace hal {
/*
CommHandlePy::~CommHandlePy() {
if (device_ctx_ != nullptr && event_ != nullptr) {
  pynative::DispatchOp(
    std::make_shared<pynative::PassthroughFrontendTask>([device_ctx = device_ctx_, event = event_]() {
      auto destroy_fn = [device_ctx, event]() {
        MS_LOG(DEBUG) << "DestroyEvent, event:" << event;
        if (device_ctx != nullptr && device_ctx->initialized()) {
          device_ctx->device_res_manager_->DestroyEvent(event);
        }
      };
      if (!runtime::OpExecutor::NeedSync()) {
        runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(
          std::make_shared<runtime::PassthroughDeviceTask>(destroy_fn));
      } else {
        destroy_fn();
      }
    }));
}
}

void CommHandlePy::RecordEvent(const device::DeviceContext *device_ctx, size_t stream_id) {
MS_EXCEPTION_IF_NULL(device_ctx_);

device_ctx_ = device_ctx;
// Call this function in device thread
device::MultiStreamController::GetInstance()->Refresh(device_ctx);
auto task_id = device::MultiStreamController::GetInstance()->LaunchTaskIdOnStream(device_ctx, stream_id);
*task_id_on_stream_ = task_id;
*record_stream_id_ = stream_id;

event_ = device_ctx->device_res_manager_->CreateEventWithFlag(false, false);
event_->RecordEvent(stream_id);
}

void CommHandlePy::Wait(const StreamPyPtr &stream) {
// Wait event async.
pynative::DispatchOp(std::make_shared<pynative::PassthroughFrontendTask>([stream, event_, record_stream_id_,
                                                                          task_id_on_stream_]() {
  auto wait_fn = [stream, event_, record_stream_id_, task_id_on_stream_]() {
    if (event_ == nullptr) {
      return;
    }

    event_->WaitEvent(stream->stream_id());

    MS_LOG(DEBUG) << "WaitEvent wait stream id:" << stream->stream_id() << ", record_stream_id:" << *record_stream_id_
                  << ", event:" << event_ << ", task_id_on_stream:" << *task_id_on_stream_;
    // Release cross stream memory event, mark record_stream_id is use stream id, wait stream id is memory stream
    // id.
    (void)device::MultiStreamController::GetInstance()->WaitEvent(stream->device_ctx(), *task_id_on_stream_,
                                                                  *record_stream_id_, stream->stream_id());
  };
  if (!runtime::OpExecutor::NeedSync()) {
    runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(std::make_shared<runtime::PassthroughDeviceTask>(wait_fn));
  } else {
    wait_fn();
  }
}));
}

void RegCommHandle(py::module *m) {
(void)py::class_<CommHandlePy, std::shared_ptr<CommHandlePy>>(*m, "CommHandle")
  .def(py::init<>())
  .def("wait", &CommHandlePy::Wait)
}*/
}  // namespace hal
}  // namespace mindspore
