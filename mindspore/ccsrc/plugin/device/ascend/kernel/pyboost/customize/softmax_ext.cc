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

#include "plugin/device/ascend/kernel/pyboost/customize/softmax_ext.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "mindapi/base/types.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {}
tensor::BaseTensorPtr SoftmaxExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                                const std::optional<Int64ImmPtr> &dim,
                                                const std::optional<Int64ImmPtr> &dtype) {
  OpRunner::InferOpOutput(op, input_tensor, dim, dtype);

  auto dim_value = dim.has_value() ? GetValue<int64_t>(dim.value()) : -1;

  BaseTensorPtr cast_input_tensor = input_tensor;
  if (dtype.has_value()) {
    auto dtype_value = static_cast<TypeId>(GetValue<int64_t>(dtype.value()));
    if (dtype_value != input_tensor->data_type()) {
      cast_input_tensor =
        PyBoostUtils::CastTensor(input_tensor, dtype_value, op->device_context()->device_context_key_.device_name_);
    }
  }

  // call aclnnSoftmax
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), cast_input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, cast_input_tensor, dim_value]() {
    MS_LOG(DEBUG) << "Run device task SoftmaxExt start";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, cast_input_tensor);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    // Call aclnnSoftmax
    LAUNCH_ACLNN(aclnnSoftmax, device_context, op->stream_id(), cast_input_tensor, dim_value, outputs[0]);
    MS_LOG(DEBUG) << "Run device task SoftmaxExt end";
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
