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

#include "kernel/ascend/pyboost/customize/cross_entropy_loss_grad.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <tuple>
#include "include/common/utils/utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr CrossEntropyLossGradAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &grad_loss, const BaseTensorPtr &log_prob,
  const BaseTensorPtr &target, const std::optional<BaseTensorPtr> &weight,
  const std::optional<BaseTensorPtr> &grad_zloss, const std::optional<BaseTensorPtr> &lse_for_zloss,
  const Int64ImmPtr &reduction, const Int64ImmPtr &ignore_index, const FP32ImmPtr &label_smoothing,
  const FP32ImmPtr &lse_square_scale_for_zloss) {
  OpRunner::InferOpOutput(op, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, reduction, ignore_index,
                          label_smoothing, lse_square_scale_for_zloss);
  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  // transform reduction enum value to corresponding value
  auto reduction_value = ops::ConvertReductionStrForAclnn(reduction_imm);
  const auto ignore_index_imm = GetValue<int64_t>(ignore_index);
  const auto label_smoothing_imm = static_cast<double>(GetValue<float>(label_smoothing));
  const auto lse_square_scale_for_zloss_imm = static_cast<double>(GetValue<float>(lse_square_scale_for_zloss));
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), grad_loss, log_prob, target, weight, grad_zloss,
                                lse_for_zloss);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, grad_loss, log_prob, target, weight, grad_zloss, lse_for_zloss, reduction_value, ignore_index_imm,
     label_smoothing_imm, lse_square_scale_for_zloss_imm]() {
      MS_LOG(DEBUG) << "Run device task CrossEntropyLossGrad start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), grad_loss, log_prob, target, weight, grad_zloss,
                                   lse_for_zloss);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
      LAUNCH_ACLNN(aclnnCrossEntropyLossGrad, device_context, op->stream_id(), grad_loss, log_prob, target, weight,
                   grad_zloss, lse_for_zloss, reduction_value, ignore_index_imm, label_smoothing_imm,
                   lse_square_scale_for_zloss_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task CrossEntropyLossGrad end";
    }));
  return op->outputs()[0];
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
