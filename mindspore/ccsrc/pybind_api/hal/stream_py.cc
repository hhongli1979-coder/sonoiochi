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
#include "pybind_api/hal/device_stream_py.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_context.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
void StreamPy::InitDeviceInfo() {
  device_name_ = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device_id_ = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device_ctx_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name_, device_id_});
  MS_EXCEPTION_IF_NULL(device_ctx_);
  device_ctx_->Initialize();
}

StreamPy::StreamPy(const int32_t &priority) {
  InitDeviceInfo();
  stream_id_ = device_ctx_->device_res_manager_->GetDeviceStreamFromPool(priority);
}

StreamPy::StreamPy(const int32_t &priority, const int32_t &stream_id) {
  InitDeviceInfo();
  stream_id_ = stream_id;
}

bool StreamPy::Query() {
  runtime::OpExecutor::GetInstance().WaitAll();
  return device_ctx_->device_res_manager_->StreamQuery(stream_id_);
}

void StreamPy::Synchronize() {
  runtime::OpExecutor::GetInstance().WaitAll();
  device_ctx_->device_res_manager_->SynchronizeStream(stream_id_);
}

void SetCurStream(const StreamPyPtr &cur_stream) {
  MS_EXCEPTION_IF_NULL(cur_stream);
  runtime::OpExecutor::GetInstance().WaitAll();
  cur_stream->device_ctx()->device_res_manager_->SetCurStream(cur_stream->stream_id());
}

void Synchronize() {
  runtime::OpExecutor::GetInstance().WaitAll();
  const auto &device_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET),
     MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  device_ctx_->Initialize();

  device_ctx->device_res_manager_->SyncAllStreams();
}

int32_t CurrentStream() {
  runtime::OpExecutor::GetInstance().WaitAll();
  const auto &device_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET),
     MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  return device_ctx->device_res_manager_->CurrentStream();
}

int32_t DefaultStream() {
  runtime::OpExecutor::GetInstance().WaitAll();
  const auto &device_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET),
     MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  return device_ctx->device_res_manager_->DefaultStream();
}

void RegStream(const py::module *m) {
  (void)py::class_<StreamPy, std::shared_ptr<StreamPy>>(*m, "Stream")
    .def(py::init([](const int64_t &priority) { return std::make_shared<StreamPy>(priority); }), py::arg("priority"))
    .def(py::init([](const int32_t &priority, const int32_t &stream_id) {
           return std::make_shared<StreamPy>(priority, stream_id);
         }),
         py::arg("priority"), py::arg("stream_id"))
    .def("query", StreamPy::Query)
    .def("synchronize", StreamPy::Synchronize);

  (void)m.def("set_cur_stream", &mindspore::SetCurStream, "Set current stream");
  (void)m.def("synchronize", &mindspore::Synchronize, "Synchronize all stream");
  (void)m.def("current_stream", &mindspore::, "Synchronize all stream");
}
}  // namespace mindspore
