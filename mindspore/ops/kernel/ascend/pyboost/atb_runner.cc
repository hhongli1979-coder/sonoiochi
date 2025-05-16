/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License")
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

#include "kernel/ascend/pyboost/atb_runner.h"
#include "debug/profiler/profiler.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "runtime/pynative/op_executor.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore::kernel::pyboost {
template <typename ParamType, typename... Args>
void ATBRunner::Init(const std::string &atb_name, const ParamType &param, const Args &...args) {
  op_name_ = atb_name;
  uint64_t hash_id = device::ascend::AtbHash(args...);
  if (hash_id != hash_id_) {
    atb::CreateOperation(param, &atb_op_);
    hash_id_ = hash_id;
  }
}

ATBRunner::~ATBRunner() { atb::DestroyOperation(atb_op_); }

void ATBRunner::GetWorkSpaceInfo(const device::DeviceContext *device_context, uint32_t stream_id,
                                 const std::vector<tensor::TensorPtr> &inputs,
                                 const std::vector<tensor::TensorPtr> &outputs) {
  for (const auto input : inputs) {
    param_setter_.Input(input);
  }
  for (const auto output : outputs) {
    param_setter_.Output(output);
  }
  stream_ptr_ = device_context->device_res_manager_->GetStream(stream_id);
  ws_size_ = device::ascend::GetWorkSpaceSize(atb_op_, param_setter_.variant_pack, stream_ptr_);
}

void ATBRunner::Run(uint32_t stream_id, const device::DeviceContext *device_context) {
  auto work_ptr = std::make_shared<kernel::pyboost::MemBlock>(device_context, ws_size_, stream_id);
  runtime::OpExecutor::DispatchLaunchTask([this, device_context, work_ptr]() {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeLaunchTask,
                                       op_name_, false);
    MS_LOG(DEBUG) << "launch task start, " << op_name_;
    device_context->device_res_manager_->BindDeviceToCurrentThread(false);
    device::ascend::Launch(atb_op_, param_setter_.variant_pack, work_ptr->ptr_, ws_size_, stream_ptr_);
    MS_LOG(DEBUG) << "launch task end, " << op_name_;
  });
  auto sync = runtime::RuntimeConf::GetInstance()->launch_blocking();
  if (sync) {
    if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name_;
    }
  }
}

MS_ATB_RUNNER_FACTORY_REG(ATBRunner, ATBRunner);
}  // namespace mindspore::kernel::pyboost
