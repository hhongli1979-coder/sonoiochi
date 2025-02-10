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
#include "kernel/ascend/pyboost/customize/move_to.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
using mindspore::transform::MoveToMode;
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MoveToAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                            const Int64ImmPtr &to, const BoolImmPtr &blocking) {
  OpRunner::InferOpOutput(op, input_tensor, to, blocking);

  auto stream_id = op->stream_id();
  auto device_context = op->device_context();
  auto to_value = MoveToMode::ConvertEnumToString(GetValue<int64_t>(to));
  auto blocking_value = GetValue<bool>(blocking);
  const auto &outputs = op->outputs();
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, outputs);

  if (blocking_value) {
    // Synchronous Move
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    if (to_value == "Ascend") {
      // Map input host to device
      // auto input_addr = map_function(inputs[kIndex0])
    } else if (to_value == "CPU") {
      // Map output device to host
      // auto output_addr = map_function(outputs[kIndex0])
    }
//    LAUNCH_ACLNN_SYNC(aclnnMoveTo, device_context, stream_id, input_addr, outputs[0]);
  } else {
    // Asynchronous Move
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, to_value]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      if (to_value == "Ascend") {
        // Map input host to device
        // auto input_addr = map_function(inputs[kIndex0])
      } else if (to_value == "CPU") {
        // Map output device to host
        // auto output_addr = map_function(outputs[kIndex0])
      }
//      LAUNCH_ACLNN_SYNC(aclnnMoveTo, device_context, stream_id, input_addr, outputs[0]);
    }));
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
