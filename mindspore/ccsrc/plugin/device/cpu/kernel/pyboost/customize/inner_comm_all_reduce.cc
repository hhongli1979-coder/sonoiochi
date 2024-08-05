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
#include "plugin/device/cpu/kernel/pyboost/customize/inner_comm_all_reduce.h"
#include <memory>
#include <utility>

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr InnerCommAllReduceCPUCustomize(const std::shared_ptr<OpRunner> &op,
                                                     const BaseTensorPtr &input_tensor, const StringImmPtr &op_type,
                                                     const StringImmPtr &group) {
  MS_LOG(DEBUG) << "InnerCommAllReduce call start";
  OpRunner::InferOpOutput(op, input_tensor);

  auto device_context = op->device_context();

  // Create device address for input tensors
  PyBoostUtils::PrepareOpInputs(device_context, op->stream_id(), input_tensor);

  // Create device address for output tensors
  PyBoostUtils::PrepareOpOutputs(device_context, op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, device_context]() {
    const auto &outputs = op->outputs();

    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    // Get inputs kernel tensors, the not-tensor value will malloc here
    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), input_tensor);

    // Get outputs kernel tensors
    const auto &output_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->output_abs()}, outputs);

    // Launch kernel
    PyBoostUtils::LaunchKernel(op->primitive(), device_context, input_address_info, output_address_info, op->stream_id(), true);
  }));
  MS_LOG(DEBUG) << "InnerCommAllReduce call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
