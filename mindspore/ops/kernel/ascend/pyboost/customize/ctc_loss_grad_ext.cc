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

#include "kernel/ascend/pyboost/customize/ctc_loss_grad_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr CTCLossGradExtAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &gradOut_tensor, const BaseTensorPtr &logProbs_tensor,
  const BaseTensorPtr &targets_tensor, const std::optional<ValueTuplePtr> &inputLengths_tensor,
  const std::optional<ValueTuplePtr> &targetLengths_tensor, const BaseTensorPtr &negLogLikelihood_tensor,
  const BaseTensorPtr &logAlpha_tensor, const Int64ImmPtr &blank, const Int64ImmPtr &reduction,
  const BoolImmPtr &zeroInfinity) {
  OpRunner::InferOpOutput(op, gradOut_tensor, logProbs_tensor, targets_tensor, inputLengths_tensor,
                          targetLengths_tensor, negLogLikelihood_tensor, logAlpha_tensor, blank, reduction,
                          zeroInfinity);

  // Convert ValuePtr to c++ scalar
  auto blank_imm = GetValue<int64_t>(blank);
  // auto reduction_value = static_cast<Reduction>(GetValue<int64_t>(reduction));
  // auto reduction_imm = ops::ConvertReductionForAclnn(reduction_value);
  auto zeroInfinity_imm = GetValue<bool>(zeroInfinity);
  std::vector<int64_t> inputLengths_vector = ConvertValueTupleToVector<int64_t>(inputLengths_tensor);
  std::vector<int64_t> targetLengths_vector = ConvertValueTupleToVector<int64_t>(targetLengths_tensor);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), gradOut_tensor, logProbs_tensor, targets_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, gradOut_tensor, logProbs_tensor, targets_tensor, inputLengths_vector, targetLengths_vector,
     negLogLikelihood_tensor, logAlpha_tensor, blank_imm, zeroInfinity_imm]() {
      MS_LOG(DEBUG) << "Run device task " << op->primitive()->name() << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), logProbs_tensor, targets_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnCtcLossBackward, device_context, op->stream_id(), gradOut_tensor, logProbs_tensor,
                   targets_tensor, inputLengths_vector, targetLengths_vector, negLogLikelihood_tensor, logAlpha_tensor,
                   blank_imm, zeroInfinity_imm, outputs[0]);
      MS_LOG(DEBUG) << "Run device task " << op->primitive()->name() << " end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
