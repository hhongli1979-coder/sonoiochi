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

#include "kernel/ascend/pyboost/customize/cross_entropy_loss.h"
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
tensor::BaseTensorPtr CrossEntropyLossAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                                      const BaseTensorPtr &target,
                                                      const std::optional<BaseTensorPtr> &weight,
                                                      const Int64ImmPtr &reduction, const Int64ImmPtr &ignore_index,
                                                      const FP32ImmPtr &label_smoothing) {
  OpRunner::InferOpOutput(op, input, target, weight, reduction, ignore_index, label_smoothing);
  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  const char *reduction_value = ops::ConvertReductionStrForAclnn(reduction_imm);
  const auto ignore_index_imm = GetValue<int64_t>(ignore_index);
  const auto label_smoothing_imm = static_cast<double>(GetValue<float>(label_smoothing));
  auto type_id = input->data_type();
  std::vector<int64_t> empty_shape({0});
  auto zloss = std::make_shared<tensor::Tensor>(type_id, empty_shape);
  auto lse_for_zloss = std::make_shared<tensor::Tensor>(type_id, empty_shape);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input, target, weight);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(),
                                 {op->outputs()[0], op->outputs()[1], zloss, lse_for_zloss});

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, input, target, weight, reduction_value, ignore_index_imm, label_smoothing_imm, zloss, lse_for_zloss]() {
      MS_LOG(DEBUG) << "Run device task CrossEntropyLoss start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), input, target, weight);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), {outputs[0], outputs[1], zloss, lse_for_zloss});
      const double LseSquareScaleForZloss = 0.0;
      const bool ReturnZloss = false;

      LAUNCH_ACLNN(aclnnCrossEntropyLoss, device_context, op->stream_id(), input, target, weight, reduction_value,
                   ignore_index_imm, label_smoothing_imm, LseSquareScaleForZloss, ReturnZloss, outputs[0], outputs[1],
                   zloss, lse_for_zloss);
      MS_LOG(DEBUG) << "Run device task CrossEntropyLoss end";
    }));

  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
