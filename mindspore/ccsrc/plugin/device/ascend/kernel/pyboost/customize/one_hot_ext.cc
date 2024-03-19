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

#include "plugin/device/ascend/kernel/pyboost/customize/one_hot_ext.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr OneHotExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &tensor_tensor,
                                           const Int64ImmPtr &num_classes) {
  OpRunner::InferOpOutput(op, tensor_tensor, num_classes);
  auto num_class_imm = GetValue<int64_t>(num_classes);
  auto dtype_ = tensor_tensor->Dtype();
  tensor::TensorPtr on_value_tensor = std::make_shared<tensor::Tensor>(1, dtype_);
  tensor::TensorPtr off_value_tensor = std::make_shared<tensor::Tensor>(0, dtype_);
  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), tensor_tensor, on_value_tensor,
                                off_value_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, tensor_tensor, num_class_imm, on_value_tensor, off_value_tensor]() {
      MS_LOG(DEBUG) << "Run device task OneHotExt start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      int64_t axis_imm = -1;
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, tensor_tensor, on_value_tensor, off_value_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnOneHot, device_context, op->stream_id(), tensor_tensor, num_class_imm, on_value_tensor,
                   off_value_tensor, axis_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task OneHotExt end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
