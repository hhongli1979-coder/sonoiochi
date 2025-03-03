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
  OpRunner::InferOpOutput(op, input_tensor, target_tensor, weight, reduction);

  // auto out = -(target_tensor * LogSigmoid(input_tensor) + (1 - target) * LogSigmoid(-input_tensor));
  auto left_part = mul(target_tensor, std::get<0>(logsigmoid(input_tensor)));
  auto rsubs_out = rsubs(target_tensor, std::make_shared<FP32Imm>(1.0), std::make_shared<FP32Imm>(1.0));
  auto right_part = mul(rsubs_out, std::get<0>(logsigmoid(neg(input_tensor))));
  auto out = neg(add(left_part, right_part));

  if (weight.has_value()) {
    out = mul(out, weight.value());
  }

  auto input_shape = input_tensor->shape();
  auto class_dim = input_shape.size() - 1;
  auto C = input_shape[class_dim];
  std::vector<ValuePtr> dim_value_ptr = {MakeValue<int64_t>(class_dim)};
  auto loss =
    divs(sum_ext(out, std::make_shared<ValueTuple>(dim_value_ptr), std::make_shared<BoolImm>(false), std::nullopt),
         std::make_shared<Int64Imm>(C));

  auto reduction_imm = static_cast<Reduction>(GetValue<int64_t>(reduction));
  // std::vector<ValuePtr> reduction_dim_value_ptr = {MakeValue<int64_t>(-1)};
  // std::transform(other_shape.begin(), other_shape.end(), std::back_inserter(reduction_dim_value_ptr),
  //               [](int64_t x) { return MakeValue(x); });
  std::vector<ValuePtr> reduction_dim_value_ptr = {};
  for (size_t dim_idx = 0; dim_idx < class_dim; ++dim_idx) {
    reduction_dim_value_ptr.emplace_back(MakeValue<int64_t>(dim_idx));
  }

  switch (reduction_imm) {
    case Reduction::MEAN:
      loss = mean_ext(loss, std::make_shared<ValueTuple>(reduction_dim_value_ptr), std::make_shared<BoolImm>(false),
                      std::nullopt);
      break;
    case Reduction::REDUCTION_SUM:
      loss = sum_ext(loss, std::make_shared<ValueTuple>(reduction_dim_value_ptr), std::make_shared<BoolImm>(false),
                     std::nullopt);
    case Reduction::NONE:
      break;
    default:
      MS_LOG(EXCEPTION) << "Unsupported reduction type: " << reduction_imm;
      break;
  }

  op->set_outputs({loss});
  return loss;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
