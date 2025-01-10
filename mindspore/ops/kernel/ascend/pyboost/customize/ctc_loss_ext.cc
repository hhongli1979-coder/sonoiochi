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

#include <string>
#include <tuple>
#include "kernel/ascend/pyboost/customize/ctc_loss_ext.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> CTCLossExtAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &logProbs_tensor, const BaseTensorPtr &targets_tensor,
  const ValueTuplePtr &inputLengths_tensor, const ValueTuplePtr &targetLengths_tensor, const Int64ImmPtr &blank,
  const Int64ImmPtr &reduction, const BoolImmPtr &zeroInfinity) {
  OpRunner::InferOpOutput(op, logProbs_tensor, targets_tensor, inputLengths_tensor, targetLengths_tensor, blank,
                          reduction, zeroInfinity);

  auto blank_imm = GetValue<int64_t>(blank);
  auto zeroInfinity_imm = GetValue<bool>(zeroInfinity);
  std::vector<int64_t> inputLengths_vector = ConvertValueTupleToVector<int64_t>(inputLengths_tensor);
  std::vector<int64_t> targetLengths_vector = ConvertValueTupleToVector<int64_t>(targetLengths_tensor);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), logProbs_tensor, targets_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, logProbs_tensor, targets_tensor, inputLengths_vector, targetLengths_vector, blank_imm, zeroInfinity_imm]() {
      auto device_context = op->device_context();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, logProbs_tensor, targets_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, op->outputs());
      MS_LOG(DEBUG) << "Run device task "
                    << " start";
      LAUNCH_ACLNN(aclnnCtcLoss, device_context, op->stream_id(), logProbs_tensor, targets_tensor, inputLengths_vector,
                   targetLengths_vector, blank_imm, zeroInfinity_imm, op->output(0), op->output(1));
      MS_LOG(DEBUG) << "Run device task "
                    << " end";
      std::vector<float> output_vector;
      (op->output(0))->data_sync();
      size_t elem_num = (op->output(0))->DataSize();
      float *elem_ptr = static_cast<float *>((op->output(0))->data_c());
      for (size_t i = 0; i < elem_num; i++) {
        output_vector.push_back(elem_ptr[i]);
      }
      MS_LOG(ERROR) << "output_vector++++++++++++++" << output_vector;
      std::vector<float> output1_vector;
      (op->output(1))->data_sync();
      size_t elem1_num = (op->output(1))->DataSize();
      float *elem1_ptr = static_cast<float *>((op->output(1))->data_c());
      for (size_t i = 0; i < elem1_num; i++) {
        output1_vector.push_back(elem1_ptr[i]);
      }
      MS_LOG(ERROR) << "output1_vector+++++++++++++++++++" << output1_vector;
    }));
  return std::make_tuple(op->output(0), op->output(1));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
