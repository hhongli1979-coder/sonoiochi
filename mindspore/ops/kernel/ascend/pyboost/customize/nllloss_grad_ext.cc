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

#include "kernel/ascend/pyboost/customize/nllloss_grad_ext.h"
#include <memory>
#include <unordered_map>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/op_register.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindapi/base/types.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr NLLLossGradExtAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                      const BaseTensorPtr &loss_grad_tensor,
                                                      const BaseTensorPtr &logits_tensor,
                                                      const BaseTensorPtr &labels_tensor,
                                                      const BaseTensorPtr &weight_tensor,
                                                      const BaseTensorPtr &total_weight_tensor, const Int64ImmPtr &reduction,
                                                      const Int64ImmPtr &ignore_index) {
  MS_LOG(DEBUG) << "NLLLossGradExt call start";
  OpRunner::InferOpOutput(op, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, total_weight_tensor, reduction, ignore_index);
  // Convert ValuePtr to c++ scalar
  auto ignore_index_imm = GetValue<int64_t>(ignore_index);
  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  // transform reduction enum value to corresponding value
  auto reduction_value = ops::ConvertReductionForAclnn(reduction_imm);

  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, total_weight_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, total_weight_tensor, reduction_value, ignore_index_imm]() {
      MS_LOG(DEBUG) << "Run device task NLLLossGradExt start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, total_weight_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnNLLLossBackward, device_context, op->stream_id(), loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, reduction_value, ignore_index_imm, total_weight_tensor, outputs[0]);
      MS_LOG(DEBUG) << "Run device task NLLLossGradExt end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore