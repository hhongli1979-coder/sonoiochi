/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/log_matrix_determinant.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/op_register.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void LogMatrixDeterminantAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &A) {
  OpRunner::InferOpOutput(op, A);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), A);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, A]() {
      MS_LOG(DEBUG) << "Run device task LogMatrixDeterminant start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, A);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, op->outputs());

      LAUNCH_ACLNN(aclnnSlogdet, device_context, op->stream_id(), A, outputs[kIndex0], outputs[kIndex1]);
      MS_LOG(DEBUG) << "Run device task LogMatrixDeterminant end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
