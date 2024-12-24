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

#include "kernel/ascend/pyboost/customize/nllloss_2d_grad.h"
#include <memory>
#include <unordered_map>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/op_register.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindapi/base/types.h"
#include "transform/acl_ir/acl_helper.h"
#include "runtime/hardware/device_context_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
mindspore::tensor::BaseTensorPtr NLLLoss2dGradAscend::Call(const mindspore::tensor::BaseTensorPtr &loss_grad_tensor, const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::tensor::BaseTensorPtr &target_tensor, const mindspore::tensor::BaseTensorPtr &weight_tensor, const mindspore::Int64ImmPtr &reduction, const mindspore::Int64ImmPtr &ignore_index, const mindspore::tensor::BaseTensorPtr &total_weight_tensor) {
    ProfileTrackerTask();
  
    NLLLoss2dGradAscend::Customize(get_op(), loss_grad_tensor, input_tensor, target_tensor, weight_tensor, reduction, ignore_index, total_weight_tensor);
    get_op()->CreateOutputSimpleInfoForView();
    ProfileTrackerInput(loss_grad_tensor, input_tensor, target_tensor, weight_tensor, reduction, ignore_index, total_weight_tensor);
    ProfileTrackerOutput(outputs_[0]);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, NLLLoss2dGrad);
tensor::BaseTensorPtr NLLLoss2dGradAscend::Customize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &loss_grad_tensor, const BaseTensorPtr &logits_tensor,
  const BaseTensorPtr &labels_tensor, const BaseTensorPtr &weight_tensor, const Int64ImmPtr &reduction,
  const Int64ImmPtr &ignore_index, const BaseTensorPtr &total_weight_tensor) {
  MS_LOG(DEBUG) << "NLLLoss2dGrad call start";
  OpRunner::InferOpOutput(op, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor, reduction, ignore_index,
                          total_weight_tensor);

  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  auto reduction_value = transform::AclHelper::ConvertMsReductionToGe(reduction_imm);

  auto ignore_index_imm = GetValue<int64_t>(ignore_index);

  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), loss_grad_tensor, logits_tensor, labels_tensor,
                                weight_tensor, total_weight_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor,
                                                  reduction_value, ignore_index_imm, total_weight_tensor]() {
      MS_LOG(DEBUG) << "Run device task NLLLoss2dGrad start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, loss_grad_tensor, logits_tensor, labels_tensor, weight_tensor,
                                   total_weight_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      ScalarPtr alpha = std::make_shared<Int64Imm>(1);
      LAUNCH_ACLNN(aclnnNLLLoss2dBackward, device_context, op->stream_id(), loss_grad_tensor, logits_tensor,
                   labels_tensor, weight_tensor, reduction_value, ignore_index_imm, total_weight_tensor, outputs[0]);
      MS_LOG(DEBUG) << "Run device task NLLLoss2dGrad end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
