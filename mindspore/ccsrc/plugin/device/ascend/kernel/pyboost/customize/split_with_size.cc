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

#include "plugin/device/ascend/kernel/pyboost/customize/split_tensor.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

void SplitWithSizeAscendCall(const std::shared_ptr<OpRunner> &op, const device::DeviceContext *device_context,
                           const tensor::TensorPtr &input_x_tensor, const ValueTuplePtr split_sections, const int64_t axis,
                           const std::vector<tensor::TensorPtr> &outputs) {
  auto split_vector = ConvertValueTupleToVector<int64_t>(split_sections);
  MS_LOG(DEBUG) << "Call start";
  LAUNCH_ACLNN(aclnnSplitwithsize, device_context, op->stream_id(), input_x_tensor, split_vector, axis, outputs[0]);
  MS_LOG(DEBUG) << "Launch end";
}

tensor::TensorPtr SplitWithSizeAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_x_tensor,
                                             const ValueTuplePtr &split_sections, const Int64ImmPtr &axis) {
  OpRunner::InferOpOutput(op, input_x_tensor, split_sections, axis);
  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_x_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_x_tensor, split_sections, axis]() {
    MS_LOG(DEBUG) << "Run device task Add start";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_x_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    auto axis_t = GetValue<int64_t>(axis);
    SplitWithSizeAscendCall(op, device_context, input_x_tensor, split_sections, axis_t, outputs);
    MS_LOG(DEBUG) << "Run device task Add end";
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
