/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/pyboost/customize/inner_comm_isend.h"
#include "kernel/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void InnerCommIsendGPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                const Int64ImmPtr &dst, const StringImmPtr &group, const Int64ImmPtr &tag) {
  OpRunner::InferOpOutput(op, input_tensor);

  MS_LOG(DEBUG) << "InnerCommIsend Launch start";
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);

  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor]() {
    auto device_context = op->device_context();

    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);

    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), input_tensor);

    // Launch kernel
    PyBoostUtils::LaunchKernel(op->primitive(), op->device_context(), input_address_info, input_address_info,
                               op->stream_id(), true);
  }));
  MS_LOG(DEBUG) << "InnerCommIsend Launch end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
