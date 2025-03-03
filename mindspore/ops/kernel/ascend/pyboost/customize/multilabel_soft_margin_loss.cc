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

#include "kernel/ascend/pyboost/customize/multilabel_soft_margin_loss.h"

#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"
#include "pyboost/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MultilabelSoftMarginLossAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                              const BaseTensorPtr &input_tensor,
                                                              const BaseTensorPtr &target_tensor,
                                                              const std::optional<BaseTensorPtr> &weight,
                                                              const Int64ImmPtr &reduction) {
  OpRunner::InferOpOutput(op, input_tensor, input_tensor, target_tensor, weight, reduction);

  // auto out = -(target_tensor * LogSigmoid(input_tensor) + (1 - target) * LogSigmoid(-input_tensor));
  auto out = neg(mul(target_tensor, log_sigmoid(input_tensor)) +
                 mul(rsubs(1, target_tensor), log_sigmoid(neg(input_tensor)))) if (weight.has_value()) {
    out = out * weight.value();
  }

  auto input_shape = input_tensor.shape();
  auto class_dim = input_shape.size() - 1;
  auto C = input_shape[class_dim];
  auto loss = sum(out, class_dim) / C;

  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  switch (reduction_imm) {
    case Reduction::kMean:
      loss = mean(loss);
      break;
    case Reduction::kSum:
      loss = sum(loss);
    case Reduction::kNone:
      break;
    default:
      MS_LOG(EXCEPTION) << "Unsupported reduction type: " << reduction_imm;
      break;
  }
  op->set_output_value(loss);
  return loss;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
