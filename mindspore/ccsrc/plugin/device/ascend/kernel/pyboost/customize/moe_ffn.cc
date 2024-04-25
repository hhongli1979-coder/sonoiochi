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

#include "plugin/device/ascend/kernel/pyboost/customize/moe_ffn.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MoeFFNAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x_tensor, const ValueTuplePtr &expertTokens,
  const BaseTensorPtr &weight1_tensor, const std::optional<BaseTensorPtr> &bias1_tensor,
  const BaseTensorPtr &weight2_tensor, const std::optional<BaseTensorPtr> &bias2_tensor,
  const std::optional<BaseTensorPtr> &scale_tensor, const std::optional<BaseTensorPtr> &offset_tensor,
  const std::optional<BaseTensorPtr> &deqScale1_tensor, const std::optional<BaseTensorPtr> &deqScale2_tensor) {
  OpRunner::InferOpOutput(op, x_tensor, expertTokens, weight1_tensor, bias1_tensor, weight2_tensor, bias2_tensor,
                          scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor);
  auto expertTokens_val = ConvertValueTupleToVector<int64_t>(expertTokens);
  // No need to convert input
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x_tensor, weight1_tensor, bias1_tensor,
                                weight2_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor,
                                deqScale2_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, x_tensor, expertTokens_val, weight1_tensor, bias1_tensor, weight2_tensor, bias2_tensor, scale_tensor,
     offset_tensor, deqScale1_tensor, deqScale2_tensor]() {
      MS_LOG(DEBUG) << "Run device task MoeFFN start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      std::string activation_string = "fastgelu";
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, x_tensor, weight1_tensor, bias1_tensor, weight2_tensor, bias2_tensor,
                                   scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);

      LAUNCH_ACLNN(aclnnMoeFFN, device_context, op->stream_id(), x_tensor, expertTokens_val, weight1_tensor,
                   bias1_tensor, weight2_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor,
                   deqScale2_tensor, activation_string, outputs[0]);
      MS_LOG(DEBUG) << "Run device task MoeFFN end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
