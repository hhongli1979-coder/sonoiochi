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

#include "plugin/device/ascend/kernel/pyboost/customize/cast.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "mindapi/base/types.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr CastAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                          const Int64ImmPtr &dtype) {
  MS_EXCEPTION_IF_NULL(op);
  const auto &op_name = op->primitive()->name();
  MS_LOG(DEBUG) << op_name << " call start";

  // Convert ValuePtr to c++ scalar
  TypeId dtype_imm = static_cast<TypeId>(GetValue<int64_t>(dtype));
  if (input_tensor->Dtype()->type_id() == dtype_imm) {
    op->GenerateInputAbstract(input_tensor, dtype);
    op->set_outputs({input_tensor});
    op->SetOutputAbstract();
    return input_tensor;
  }

  OpRunner::InferOpOutput(op, input_tensor, dtype);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, op_name, input_tensor, dtype_imm]() {
    MS_LOG(DEBUG) << "Run device task " << op_name << " end";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);

    LAUNCH_ACLNN(aclnnCast, device_context, op->stream_id(), input_tensor, dtype_imm, outputs[0]);
    MS_LOG(DEBUG) << "Run device task " << op_name << " end";
  }));

  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
