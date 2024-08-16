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

#include "plugin/device/ascend/kernel/pyboost/customize/moe_init_routing.h"
#include <memory>
#include <functional>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "kernel/pyboost/auto_generate/contiguous.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void MoeInitRoutingAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor,
                                   const BaseTensorPtr &row_idx_tensor, const BaseTensorPtr &expert_idx_tensor,
                                   const Int64ImmPtr &activate_num) {
  MS_LOG(DEBUG) << "Call MoeInitRouting start";
  // Convert ValuePtr to c++ scalar
  OpRunner::InferOpOutput(op, x_tensor, row_idx_tensor, expert_idx_tensor, activate_num);
  auto activate_num_imm = GetValue<int64_t>(activate_num);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x_tensor, row_idx_tensor, expert_idx_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, x_tensor, row_idx_tensor, expert_idx_tensor, activate_num_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x_tensor, row_idx_tensor, expert_idx_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnMoeInitRouting, device_context, op->stream_id(), x_tensor, row_idx_tensor, expert_idx_tensor,
                   activate_num_imm, outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
      MS_LOG(DEBUG) << "Launch MoeInitRouting end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
